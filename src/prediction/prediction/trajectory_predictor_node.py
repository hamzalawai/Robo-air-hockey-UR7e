"""Convert a fresh table-frame puck observation to a defense-line crossing."""

import json
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from std_msgs.msg import String

from airhockey_msgs.msg import ArmStatus, GoalCrossing, PlayTravelTimes, PuckState, StrikeWindow

from prediction.offense import contact_lines
from prediction.box_config import checked_travel_map, configured_play_box
from prediction.puck_physics import CrossingForecast, ShotPath, State, Table, choose_box_crossing


class TrajectoryPredictor(Node):
    def __init__(self):
        super().__init__('trajectory_predictor_node')
        defaults = {
            'table_length': 0.0, 'table_width': 0.0, 'puck_radius': 0.0,
            'defense_line_x': -0.26, 'extra_latency': 0.0, 'max_bounces': 2,
            'wall_restitution': 1.0, 'min_speed': 0.05, 'horizon': 2.5,
            'linear_drag': 0.0, 'wall_restitution_std': 0.0,
            'max_capture_age': 0.20, 'max_detection_gap': 0.10, 'future_tolerance': 0.03,
        }
        self.p = {name: self.declare_parameter(name, value).value
                  for name, value in defaults.items()}
        p = self.p
        self.table = Table(p['table_length'], p['table_width'], p['puck_radius'],
                           p['wall_restitution'], p['linear_drag'])
        if (not -self.table.length / 2 < p['defense_line_x'] < 0 or
                not 0 <= p['max_bounces'] <= 255 or
                not all(math.isfinite(p[name]) and p[name] > 0 for name in
                        ('min_speed', 'horizon', 'max_capture_age', 'max_detection_gap')) or
                not all(math.isfinite(p[name]) and p[name] >= 0 for name in
                        ('extra_latency', 'future_tolerance', 'wall_restitution_std'))):
            raise ValueError('invalid prediction timing, defense line, or bounce settings')
        self.publisher = self.create_publisher(GoalCrossing, '/prediction/goal_crossing', 1)
        self.paddle_radius = self.declare_parameter('paddle_radius', 0.0).value
        travel = self.declare_parameter('strike_travel', 0.025).value
        self.window_pub = None
        if self.paddle_radius > 0 and travel > 0:
            self.contact_lines = contact_lines(p['defense_line_x'], self.paddle_radius + self.table.puck_radius, travel)
            self.window_pub = self.create_publisher(StrikeWindow, '/prediction/strike_window', 1)
        self.box = configured_play_box(self)
        if self.box is not None:
            self.move_time_gain = self.declare_parameter('move_time_gain', 4.1).value
            self.hysteresis = self.declare_parameter('hysteresis', 0.004).value
            self.arm_status_age = self.declare_parameter('arm_status_age', 0.35).value
            if not (0 <= self.hysteresis < math.inf and all(math.isfinite(v) and v > 0 for v in
                    (self.move_time_gain, self.paddle_radius, self.arm_status_age))):
                raise ValueError('box defense needs positive travel gain, striker radius and feedback age')
            self.arm_status = None
            self.travel_times = None
            self.box_pub = self.create_publisher(GoalCrossing, '/prediction/box_crossing', 1)
            self.create_subscription(ArmStatus, '/ur7e/arm_status', self.on_arm_status, 1)
            self.create_subscription(PlayTravelTimes, '/ur7e/play_travel_times', self.on_travel_times, 1)
        self.declare_parameter('trace_timing', False)
        self.timing_pub = self.create_publisher(String, '/airhockey/timing', 20)
        self.create_subscription(PuckState, '/vision/puck_state', self.on_state,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.last_stamp_ns = None

    def on_arm_status(self, msg):
        self.arm_status = msg

    def on_travel_times(self, msg):
        self.travel_times = checked_travel_map(msg, self.box)

    def box_crossing(self, state, now_ns, age, flight, forecast):
        p = self.p
        arm = self.arm_status
        paddle, scale = (p['defense_line_x'], 0.0), 0.75
        times = None
        if (arm is not None and arm.header.frame_id == 'table' and
                arm.state in (ArmStatus.STATE_IDLE, ArmStatus.STATE_MOVING, ArmStatus.STATE_AT_TARGET) and
                0 <= (now_ns - Time.from_msg(arm.header.stamp).nanoseconds) * 1e-9 <= self.arm_status_age and
                math.isfinite(arm.paddle_x) and math.isfinite(arm.paddle_y) and 0 < arm.speed_scaling <= 1):
            paddle, scale = (arm.paddle_x, arm.paddle_y), arm.speed_scaling
            if (arm.state != ArmStatus.STATE_MOVING and self.travel_times is not None
                    and 0 <= now_ns - self.travel_times[0] <= 1_000_000_000):
                times = self.travel_times[1]
        return choose_box_crossing(state, self.table, self.box, paddle, scale,
                                   max(age, 0.0) + p['extra_latency'], p['defense_line_x'],
                                   self.paddle_radius, self.move_time_gain, p['max_bounces'],
                                   p['min_speed'], p['horizon'], forecast=forecast, flight=flight,
                                   travel_times=times, hysteresis=self.hysteresis)

    def on_state(self, msg):
        start = time.monotonic_ns()
        now_ns = self.get_clock().now().nanoseconds
        stamp_ns = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        if stamp_ns < 0:
            return
        age = (now_ns - stamp_ns) * 1e-9
        p = self.p
        if not -p['future_tolerance'] <= age <= p['max_capture_age']:
            self.get_logger().warn('Puck timestamp is outside the capture age limit. '
                                   'Check the Jetson and lab PC clocks.',
                                   throttle_duration_sec=5.0)
        if self.last_stamp_ns is not None and stamp_ns <= self.last_stamp_ns:
            if -p['future_tolerance'] <= (now_ns - self.last_stamp_ns) * 1e-9 <= p['max_capture_age']:
                return
        state = State(msg.x, msg.y, msg.vx, msg.vy)
        valid = (
            msg.header.frame_id == 'table' and msg.status == PuckState.STATUS_TRACKING and
            -p['future_tolerance'] <= age <= p['max_capture_age'] and
            0 <= msg.time_since_detection <= p['max_detection_gap'] and
            all(map(math.isfinite, (state.x, state.y, state.vx, state.vy))) and
            abs(state.x) <= self.table.length / 2 + 0.01 and
            abs(state.y) <= self.table.side_wall + 0.01)
        if -p['future_tolerance'] <= age <= p['max_capture_age']:
            self.last_stamp_ns = stamp_ns
        flight = ShotPath(state, self.table, p['max_bounces'], p['min_speed'], p['horizon']) if valid else None
        forecast = (CrossingForecast(state, self.table, msg.covariance, p['wall_restitution_std'])
                    if flight and flight.times else None)
        crossing = flight.crossing(p['defense_line_x']) if flight else None
        defense = self.crossing_message(msg, state, crossing, valid, stamp_ns, age, forecast)
        self.publisher.publish(defense)
        if self.box is not None:
            crossing = self.box_crossing(state, now_ns, age, flight, forecast) if forecast else None
            defense = self.crossing_message(msg, state, crossing, valid, stamp_ns, age, forecast)
            self.box_pub.publish(defense)
        # Use the same flight and uncertainty model as box defense. A defense-only
        # round has no strike-window subscriber and does no extra contact evaluation.
        if self.window_pub is not None and self.window_pub.get_subscription_count():
            contacts = []
            if forecast is not None:
                for x in self.contact_lines:
                    candidate = flight.crossing(x)
                    if candidate is not None:
                        contact = self.crossing_message(msg, state, candidate, valid, stamp_ns, age, forecast)
                        if contact.will_cross:
                            contacts.append(contact)
            self.window_pub.publish(StrikeWindow(defense=defense, contacts=contacts,
                                                 wall_restitution=self.table.restitution,
                                                 linear_drag=self.table.drag))
        if self.get_parameter('trace_timing').value:
            self.timing_pub.publish(String(data=json.dumps({
                'stage': 'prediction', 'frame_ns': stamp_ns, 'receive_ns': now_ns,
                'processing_ns': time.monotonic_ns() - start,
            })))

    def crossing_message(self, msg, state, crossing, valid, stamp_ns, age, forecast):
        result = GoalCrossing()
        result.header.stamp = msg.header.stamp
        result.header.frame_id = 'table'
        result.tracking_valid = valid
        p = self.p
        if valid:
            # Correct the frame receipt stamp for a measured sensor-to-receipt delay.
            # Elapsed time in the message is still relative to the original header.
            elapsed = crossing.elapsed - p['extra_latency'] if crossing else 0.0
            if crossing and elapsed > max(0.0, age):
                std = forecast.lateral_std(crossing)
                if math.isfinite(std):
                    result.will_cross = True
                    result.y_cross, result.y_cross_std = crossing.y, std
                    result.vx_cross, result.vy_cross = crossing.vx, crossing.vy
                    result.time_to_cross = elapsed
                    result.t_cross = Time(nanoseconds=stamp_ns + round(elapsed * 1e9)).to_msg()
                    result.num_bounces = crossing.bounces
                    xs, ys = zip(*crossing.path)
                    result.path_x, result.path_y = list(xs), list(ys)
                else:
                    result.tracking_valid = False
            elif crossing:
                result.tracking_valid = False
            elif (resting := state.resting_position(msg.time_since_detection, p['min_speed'])) is not None:
                # A stationary puck has a one-point path. Keep the source stamp
                # so the planner can line up without joining two ROS topics.
                result.path_x, result.path_y = [resting[0]], [resting[1]]
        return result


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = TrajectoryPredictor()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
