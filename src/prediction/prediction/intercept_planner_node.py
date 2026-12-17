"""Turn crossing predictions into fresh hold, block, or strike targets."""

from dataclasses import MISSING, fields, replace
import json
import math
import time

import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from std_msgs.msg import String

from airhockey_msgs.msg import (ArmStatus, GoalCrossing, PaddleTarget, PlayTravelTimes, PuckState,
                                StrikeWindow, TableCalibration)

from prediction.offense import Opportunity, ReturnPlanner
from prediction.possession import DelayedOffensivePlay, OffensivePlay, Play
from prediction.puck_physics import State, Table
from prediction.intercept import InterceptParams, InterceptPlanner, Mode, Target
from prediction.box_config import checked_travel_map, configured_play_box


class InterceptPlannerNode(Node):
    def __init__(self):
        super().__init__('intercept_planner_node')
        # Live geometry has no synthetic defaults. The demo launch supplies its own file.
        names = {'length': 'table_length', 'width': 'table_width', 'line_x': 'defense_line_x'}
        params = {field.name: self.declare_parameter(
            names.get(field.name, field.name), 0.0 if field.default is MISSING else field.default
        ).value for field in fields(InterceptParams)}
        settings = InterceptParams(**params)
        box = configured_play_box(self)
        self.planner = InterceptPlanner(replace(settings, strike_enabled=False), box)
        returns = ReturnPlanner(
            settings, box=box, move_speed=self.declare_parameter('play.max_speed', 0.2).value,
            acceleration=self.declare_parameter('offense.acceleration', 1.0).value,
            dispatch_margin=self.declare_parameter('offense.dispatch_margin', 0.070).value,
            timing_tolerance=self.declare_parameter('play.strike_timing_tolerance', 0.04).value,
            corner_radius=self.declare_parameter('corner_radius', 0.0).value)
        play_args = (returns, self.declare_parameter('offense.slow_puck_speed', .14).value,
                     self.declare_parameter('horizon', 2.5).value,
                     self.declare_parameter('offense.retry_delay', 1.0).value)
        self.standard_play = OffensivePlay(*play_args)
        self.test_play = DelayedOffensivePlay(*play_args)
        self.return_planner = self.standard_play
        self.declare_parameter('offense_test', False)
        self.extra_latency = self.declare_parameter('extra_latency', 0.0).value
        if not 0 <= self.extra_latency < math.inf:
            raise ValueError('extra_latency must be nonnegative and finite')
        geometry_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(TableCalibration, '/vision/table_calibration', self.on_calibration, geometry_qos)
        self.create_subscription(PointStamped, '/vision/crease_center_table', self.on_crease, geometry_qos)
        self.travel_times = None
        self.offense = None
        self.forecast_sub = None
        self.puck_sub = None
        self.pucks, self.windows = {}, {}
        if self.planner.box is not None:
            box = self.planner.box
            self.get_logger().info(f'Box defense: striker center x [{box.x_min:.3f}, {box.x_max:.3f}], '
                                   f'y [{box.y_min:.3f}, {box.y_max:.3f}] m in table frame')
        self.max_age = self.declare_parameter('max_capture_age', 0.20).value
        self.future_tolerance = self.declare_parameter('future_tolerance', 0.03).value
        self.arm_status_age = self.declare_parameter('arm_status_age', 0.35).value
        if not (0 < self.max_age < math.inf and 0 < self.arm_status_age < math.inf and
                0 <= self.future_tolerance < math.inf):
            raise ValueError('invalid observation or arm status age')
        self.require_arm = self.declare_parameter('require_arm', True).value
        self.arm_status = None
        self.target = None
        self.pending_position = None
        self.last_frame_ns = None
        self.publisher = self.create_publisher(PaddleTarget, '/prediction/paddle_target', 1)
        self.declare_parameter('trace_timing', False)
        self.timing_pub = self.create_publisher(String, '/airhockey/timing', 20)
        if box is not None:
            self.create_subscription(PlayTravelTimes, '/ur7e/play_travel_times', self.on_travel_times, 1)
        self.select_forecast()
        self.create_subscription(TimeMsg, '/ur7e/rejected_strike', self.on_rejected,
                                 QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(TimeMsg, '/ur7e/completed_strike', self.on_completed, 10)
        self.create_subscription(ArmStatus, '/ur7e/arm_status', self.on_arm_status, 1)
        self.create_timer(0.025, self.on_timer)

    def on_calibration(self, msg):
        r = self.return_planner.returns
        if (msg.valid and len({i for i in msg.marker_ids if i >= 0}) >= 2 and
                math.isfinite(msg.table_length) and msg.table_length > 2*r.p.puck_radius):
            goal_x = msg.table_length/2
            if abs(r.goal_x - goal_x) > 1e-6:
                self.return_planner.reset()
                r.goal_x = goal_x

    def on_crease(self, msg):
        r, pt = self.return_planner.returns, msg.point
        if not msg.header.frame_id:
            center = 0.
        elif (msg.header.frame_id == 'table' and -r.p.length*.6 <= pt.x < -r.p.length*.25 and
              abs(pt.y) + r.p.goal_width/2 <= r.p.width/2):
            center = pt.y
        else:
            return
        if abs(r.goal_y-center) > 1e-6:
            self.return_planner.reset()
            r.goal_y = center

    def select_forecast(self):
        """Exactly one source of commands, including when reusing the setup planner."""
        enabled = self.get_parameter('strike_enabled').value
        play = self.test_play if enabled and self.get_parameter('offense_test').value else self.standard_play
        if self.forecast_sub is not None:
            if enabled == (self.offense is not None) and self.return_planner is play:
                return
            self.destroy_subscription(self.forecast_sub)
            if self.puck_sub is not None:
                self.destroy_subscription(self.puck_sub)
                self.puck_sub = None
            self.pucks.clear()
            self.windows.clear()
            self.planner.reset()
            now = self.get_clock().now()
            self.last_frame_ns = now.nanoseconds
            self.publish(Target(Mode.HOLD), now.to_msg())
        self.return_planner = play
        play.reset()
        self.offense = play if enabled else None
        if enabled:
            self.puck_sub = self.create_subscription(PuckState, '/vision/puck_state', self.on_puck,
                QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))
            self.forecast_sub = self.create_subscription(StrikeWindow, '/prediction/strike_window', self.on_window, 1)
        else:
            topic = '/prediction/box_crossing' if self.planner.box else '/prediction/goal_crossing'
            self.forecast_sub = self.create_subscription(GoalCrossing, topic, self.on_crossing, 1)
        mode = 'Defense' if not enabled else 'Offense Test' if play is self.test_play else 'Offense'
        self.get_logger().info(f'{mode} planner enabled')

    def on_timer(self):
        self.select_forecast()
        self.check_expiry()

    def on_travel_times(self, msg):
        self.travel_times = checked_travel_map(msg, self.planner.box)

    def on_arm_status(self, msg):
        self.arm_status = msg

    def arm_ready(self, now_ns):
        if not self.require_arm:
            return True, 0.0, 1.0
        status = self.arm_status
        if status is None or status.header.frame_id != 'table':
            return False, 0.0, 0.0
        stamp_ns = status.header.stamp.sec * 10**9 + status.header.stamp.nanosec
        ready = (0 <= (now_ns - stamp_ns) * 1e-9 <= self.arm_status_age and
                 status.state in (ArmStatus.STATE_IDLE, ArmStatus.STATE_MOVING,
                                  ArmStatus.STATE_AT_TARGET) and
                 math.isfinite(status.paddle_x) and math.isfinite(status.paddle_y))
        eta = status.time_to_target
        scale = status.speed_scaling if 0 < status.speed_scaling <= 1.0 else 0.0
        return ready, eta if math.isfinite(eta) and eta > 0 else 0.0, scale

    def publish(self, target, stamp, deadline=None):
        self.pending_position = None
        msg = PaddleTarget()
        msg.header.frame_id = 'table'
        msg.header.stamp = stamp
        msg.mode = int(target.mode)
        msg.x, msg.y, msg.vx, msg.vy = target.x, target.y, target.vx, target.vy
        msg.committed = target.committed
        msg.confidence = target.confidence
        if deadline is not None:
            msg.deadline = deadline
        self.target = msg
        if self.offense is not None and target.mode in (Mode.DRIVE, Mode.STRIKE):
            self.offense.sent(Time.from_msg(msg.deadline).nanoseconds)
        self.publisher.publish(msg)

    def confirm_position(self, target, now_ns):
        """Require two consecutive valid observations for a disruptive position revision."""
        previous = self.target
        pending = self.pending_position
        self.pending_position = None
        if previous is None or previous.mode not in (Mode.HOME, Mode.BLOCK):
            return True
        if target.mode not in (Mode.HOME, Mode.BLOCK):
            return True
        stamp = previous.header.stamp
        age = (now_ns - (stamp.sec * 10**9 + stamp.nanosec)) * 1e-9
        deadline = previous.deadline.sec * 10**9 + previous.deadline.nanosec
        if not -self.future_tolerance <= age < self.max_age or (deadline and deadline <= now_ns):
            return True
        if previous.mode == Mode.HOME and target.mode == Mode.BLOCK:
            return True  # Start on the first prediction of an incoming shot.
        params = self.planner.params
        tolerance = params.paddle_radius if target.mode == Mode.BLOCK else params.hysteresis
        dx, dy = target.x - previous.x, target.y - previous.y
        if previous.mode == target.mode and math.hypot(dx, dy) <= tolerance:
            return True
        if pending is not None and pending.mode == target.mode:
            if previous.mode != target.mode or (pending.x - previous.x) * dx + (pending.y - previous.y) * dy > 0:
                return True
        self.pending_position = target
        return False

    def on_window(self, window):
        if self.offense is None:
            return
        if not window.defense.tracking_valid and self.offense.windup is None:
            self.on_crossing(window.defense, window)
            return
        stamp = Time.from_msg(window.defense.header.stamp).nanoseconds
        self.windows[stamp] = window
        self.match_frame(stamp)

    def on_puck(self, puck):
        if self.offense is not None:
            stamp = Time.from_msg(puck.header.stamp).nanoseconds
            self.pucks[stamp] = puck
            self.match_frame(stamp)

    def match_frame(self, stamp):
        # Either DDS subscription can arrive first. Never use a velocity from
        # another exposure to aim a swing at this forecast.
        if stamp in self.windows and stamp in self.pucks:
            window = self.windows.pop(stamp)
            self.on_crossing(window.defense, window, self.pucks.pop(stamp))
        for frames in (self.windows, self.pucks):
            if len(frames) > 8:
                del frames[min(frames)]

    def on_rejected(self, deadline):
        if self.offense is not None:
            self.offense.reject(Time.from_msg(deadline).nanoseconds)

    def on_completed(self, deadline):
        if self.offense is not None:
            self.offense.completed(Time.from_msg(deadline).nanoseconds, self.get_clock().now().nanoseconds)

    def offensive_return(self, window, puck, valid, now_ns, paddle, scale, arm_eta):
        defense = window.defense
        p = self.planner.params
        if not (valid and 0 < scale <= 1 and self.offense.returns.inside(*paddle) and
                puck is not None and puck.header.frame_id == 'table' and
                puck.status == PuckState.STATUS_TRACKING and
                all(map(math.isfinite, (puck.x, puck.y, puck.vx, puck.vy))) and
                0 <= window.wall_restitution <= 1 and 0 <= window.linear_drag < math.inf):
            return self.offense.return_home(paddle, scale)
        if puck.time_since_detection != 0.:
            self.offense.recover()
            return Play(Target(Mode.HOLD), 'hold')
        table = Table(p.length, p.width, p.puck_radius, window.wall_restitution, window.linear_drag)
        contacts = []
        for crossing in (defense, *window.contacts):
            if (crossing.tracking_valid and crossing.will_cross and
                    crossing.header.frame_id == 'table' and crossing.header.stamp == defense.header.stamp and
                    crossing.t_cross.sec >= 0 and
                    len(crossing.path_x) == len(crossing.path_y) and len(crossing.path_x) >= 2):
                contacts.append(Opportunity(crossing.path_x[-1], crossing.y_cross, crossing.vx_cross,
                                            crossing.vy_cross, crossing.y_cross_std,
                                            Time.from_msg(crossing.t_cross).nanoseconds, crossing.num_bounces))
        if self.target is not None and self.target.mode in (Mode.HOME, Mode.BLOCK):
            age = (now_ns - Time.from_msg(self.target.header.stamp).nanoseconds) * 1e-9
            if -self.future_tolerance <= age <= self.max_age:
                # The arm preempts this position move. Reserve time for cancellation
                # and charge the new stroke from the measured paddle position.
                arm_eta = min(arm_eta, self.offense.returns.margin)
        times = None
        if (valid and self.require_arm and self.arm_status.state != ArmStatus.STATE_MOVING and
                self.travel_times is not None and 0 <= now_ns - self.travel_times[0] <= 1_000_000_000):
            times = self.travel_times[1]
        var_x, var_y = puck.covariance[0], puck.covariance[5]
        if not all(math.isfinite(v) and v >= 0 for v in (var_x, var_y)):
            return self.offense.return_home(paddle, scale)
        observed_ns = Time.from_msg(puck.header.stamp).nanoseconds - round(self.extra_latency*1e9)
        return self.offense.update(contacts, state=State(puck.x, puck.y, puck.vx, puck.vy),
                                   observed_ns=observed_ns, position_std=math.sqrt(max(var_x, var_y)),
                                   incoming=defense.will_cross or bool(contacts), now_ns=now_ns, paddle=paddle,
                                   scale=scale, arm_eta=arm_eta, table=table, travel_times=times)

    def on_crossing(self, msg, window=None, puck=None):
        if (window is not None) != (self.offense is not None):
            return  # Discard callbacks queued by the previously selected subscription.
        started = time.monotonic_ns()
        now_ns = self.get_clock().now().nanoseconds
        stamp_ns = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        deadline_ns = msg.t_cross.sec * 10**9 + msg.t_cross.nanosec
        age = (now_ns - stamp_ns) * 1e-9
        comparable = (self.last_frame_ns is not None and
                      -self.future_tolerance <= (now_ns - self.last_frame_ns) * 1e-9 <= self.max_age)
        if window is not None and self.last_frame_ns is not None and not comparable:
            self.offense.recover()
        if comparable and (stamp_ns < self.last_frame_ns or
                           (stamp_ns == self.last_frame_ns and msg.tracking_valid)):
            return
        if stamp_ns >= 0 and -self.future_tolerance <= age <= self.max_age:
            self.last_frame_ns = stamp_ns
        ready, arm_eta, scale = self.arm_ready(now_ns)
        frame_ready = (stamp_ns >= 0 and msg.header.frame_id == 'table' and ready and
                       -self.future_tolerance <= age <= self.max_age)
        valid = frame_ready and msg.tracking_valid
        resting_puck = ((msg.path_x[0], msg.path_y[0])
                        if not msg.will_cross and len(msg.path_x) == len(msg.path_y) == 1 else None)
        paddle = self.offense.returns.home if window is not None else (self.planner.params.line_x, 0.0)
        if (self.planner.box is not None or window is not None) and self.require_arm and ready:
            paddle = (self.arm_status.paddle_x, self.arm_status.paddle_y)
        if self.planner.box is not None and msg.will_cross and (
                not len(msg.path_x) or len(msg.path_x) != len(msg.path_y)):
            valid = False
        coasting = (puck is not None and puck.status == PuckState.STATUS_TRACKING and
                    puck.header.frame_id == 'table' and 0. < puck.time_since_detection <= self.max_age)
        if (coasting and valid and scale > 0 and self.require_arm and self.offense.returns.inside(*paddle)
                and self.target is not None and self.target.mode in (Mode.DRIVE, Mode.STRIKE)
                and self.arm_status.state == ArmStatus.STATE_MOVING
                and math.hypot(self.arm_status.target_x-self.target.x,
                               self.arm_status.target_y-self.target.y) <= self.planner.params.hysteresis
                and now_ns < Time.from_msg(self.target.deadline).nanoseconds
                and 0 <= now_ns-Time.from_msg(self.target.header.stamp).nanoseconds <= 80_000_000):
            # A brief occlusion during a stroke already tracked by the arm. No new
            # command or timestamp is issued from the extrapolated observation.
            return
        if (coasting and frame_ready and window is not None and scale > 0 and self.offense.returns.inside(*paddle)
                and self.target is not None and self.target.mode in (Mode.HOME, Mode.BLOCK)):
            # An already checked approach may finish even after the crossing
            # forecast expires. Keep the original capture stamp and deadline.
            windup = self.target.mode == Mode.HOME and self.offense.windup is not None and not msg.will_cross
            age_s = (now_ns - Time.from_msg(self.target.header.stamp).nanoseconds)*1e-9
            deadline = Time.from_msg(self.target.deadline).nanoseconds
            if (valid or windup) and -self.future_tolerance <= age_s < self.max_age and (not deadline or now_ns < deadline):
                return
        if window is not None and resting_puck is not None and resting_puck[0] <= 0:
            resting_puck = None
        target = self.planner.update(valid=valid, will_cross=msg.will_cross, y=msg.y_cross,
                                     std=msg.y_cross_std, vx=msg.vx_cross, vy=msg.vy_cross,
                                     remaining=(deadline_ns - now_ns) * 1e-9, arm_eta=arm_eta,
                                     speed_scaling=scale, resting_puck=resting_puck, paddle_xy=paddle,
                                     goal_center_y=self.offense.returns.goal_y if window is not None else 0.,
                                     crossing_x=msg.path_x[-1] if msg.will_cross and len(msg.path_x) else None)
        deadline = msg.t_cross if target.mode in (Mode.BLOCK, Mode.STRIKE) else None
        choice = None
        if window is not None:
            choice = self.offensive_return(window, puck, valid, now_ns, paddle, scale if ready else 0., arm_eta)
            if choice:
                target, deadline_ns = choice.target, choice.deadline_ns
                deadline = Time(nanoseconds=deadline_ns).to_msg() if deadline_ns else None
        publish = ((choice is not None and choice.action not in ('stage', 'windup')) or
                   self.confirm_position(target, now_ns))
        if publish:
            stamp = msg.header.stamp
            if choice and choice.action in ('recover', 'hold') and not -self.future_tolerance <= age <= self.max_age:
                stamp = Time(nanoseconds=now_ns).to_msg()
            self.publish(target, stamp, deadline)
        if self.get_parameter('trace_timing').value:
            event = {
                'stage': 'intercept', 'frame_ns': stamp_ns, 'receive_ns': now_ns,
                'processing_ns': time.monotonic_ns() - started, 'published': publish,
                'mode': int(target.mode), 'tracking_valid': bool(msg.tracking_valid),
                'arm_ready': bool(ready), 'capture_age_ms': age * 1000,
                'deadline_remaining_ms': (deadline_ns - now_ns) / 1e6 if deadline_ns else None,
            }
            if window is not None:
                event['offense_action'] = 'fallback'
            if choice:
                event['offense_action'] = choice.action
                stroke = choice.stroke
                if stroke:
                    event.update(contact_x=stroke.puck.x, aim_y=stroke.aim_y, bank=stroke.bank,
                                 preparing=stroke.preparing, single_motion=stroke.from_paddle)
            self.timing_pub.publish(String(data=json.dumps(event)))

    def check_expiry(self):
        msg = self.target
        now = self.get_clock().now()
        if self.offense is not None and (self.last_frame_ns is None or
                not -self.future_tolerance <= (now.nanoseconds-self.last_frame_ns)*1e-9 <= self.max_age):
            ready, _, scale = self.arm_ready(now.nanoseconds)
            paddle = ((self.arm_status.paddle_x, self.arm_status.paddle_y)
                      if self.require_arm and ready else self.offense.returns.home)
            self.planner.reset()
            target = self.offense.return_home(paddle, scale if ready else 0.).target
            # Only a checked recovery position gets a fresh local timestamp during camera silence.
            if (msg is None or msg.mode != target.mode or
                    (now.nanoseconds - Time.from_msg(msg.header.stamp).nanoseconds)*1e-9 >= self.max_age/2):
                self.publish(target, now.to_msg())
            return
        if msg is None or msg.mode == PaddleTarget.MODE_HOLD:
            return
        age = (now.nanoseconds - msg.header.stamp.sec * 10**9 - msg.header.stamp.nanosec) * 1e-9
        deadline = msg.deadline.sec * 10**9 + msg.deadline.nanosec
        ready, _, _ = self.arm_ready(now.nanoseconds)
        if (not -self.future_tolerance <= age <= self.max_age or
                (deadline and deadline <= now.nanoseconds) or not ready):
            self.planner.reset()
            if self.offense is not None:
                self.offense.recover()
            self.publish(Target(Mode.HOLD), now.to_msg())


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = InterceptPlannerNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
