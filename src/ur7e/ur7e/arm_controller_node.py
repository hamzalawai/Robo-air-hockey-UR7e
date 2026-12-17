"""Execute fresh paddle targets with the held striker and checked MoveIt paths."""

from dataclasses import dataclass
import json
import math
import threading
import time
from collections import OrderedDict

from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import PointStamped
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.serialization import deserialize_message, serialize_message
from rclpy.time import Time
from std_msgs.msg import String
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformException, TransformListener
from trajectory_msgs.msg import JointTrajectory

from airhockey_msgs.msg import ArmStatus, PaddleTarget, PlayTravelTimes

from ur7e import grip_store
from ur7e.constants import UR_JOINT_NAMES
from ur7e.motion_profile import joint_time_stretch
from ur7e.moveit_interface import MoveItArm, spin_in_background
from ur7e import play_box as pb
from ur7e.pick_math import quat_angle, tool_offset_to_base
from ur7e.safety import WorkspaceLimits, disk_inside_table, inside_convex, nearest_in_convex
from ur7e.table_boundary import inset_convex
from ur7e.strike_motion import (contact_timing, follow_through_distance, on_strike_line,
                                peak_cartesian_speed, ramp_into_contact)


STRIKE_MODES = (PaddleTarget.MODE_STRIKE, PaddleTarget.MODE_DRIVE)


@dataclass(frozen=True)
class PlayGoal:
    mode: int
    point: tuple
    stamp_ns: int
    deadline_ns: int = 0
    direction: tuple = (0.0, 0.0)
    speed: float = 0.0
    manual: bool = False


@dataclass(frozen=True)
class BoxReturnPath:
    """The single straight approach from a measured wrist pose to the inset play box."""
    start: tuple
    end: tuple
    play_z: float
    z_tolerance: float
    offset: tuple
    registration: tuple
    table_geometry: tuple
    corner_radius: float
    boundary: tuple
    play_box: pb.PlayBox | None = None

    def progress(self, point):
        dx, dy = self.end[0] - self.start[0], self.end[1] - self.start[1]
        return ((point[0] - self.start[0])*dx + (point[1] - self.start[1])*dy) / math.hypot(dx, dy)

    def check(self, x, y, z):
        if not all(map(math.isfinite, (x, y, z))) or abs(z - self.play_z) > self.z_tolerance:
            return False, 'return left the playing height'
        distance = math.dist(self.start, self.end)
        along = self.progress((x, y))
        cross = abs((x-self.start[0])*(self.end[1]-self.start[1])
                    - (y-self.start[1])*(self.end[0]-self.start[0])) / distance
        if not (-0.0003 <= along <= distance + .0005 and cross <= .0005):
            return False, 'return left the straight approach'
        if self.boundary is not None and not inside_convex(self.boundary, x, y):
            return False, 'return outside recorded table boundary'

        translation, (qx, qy, qz, qw) = self.registration
        center = (x-self.offset[0], y-self.offset[1], z)
        if self.boundary is not None and not inside_convex(self.boundary, *center[:2]):
            return False, 'striker outside recorded table boundary'
        tx, ty, _ = pb.rotate((-qx, -qy, -qz, qw), tuple(v-t for v,t in zip(center, translation)))
        if self.play_box and not self.play_box.clears_goal_corners(tx, ty):
            return False, 'return outside goal-side diagonals'
        length, width, radius = self.table_geometry
        # Include tracking tolerance at the rails and on the opponent's half.
        radius += .001
        if tx + radius > 0 or not disk_inside_table(tx, ty, length, width, radius):
            return False, 'striker outside the robot half or rail clearance'
        r = self.corner_radius
        if not 0 <= r <= min(length, width)/2:
            return False, 'invalid table corner geometry'
        if r > radius and math.hypot(max(0., abs(tx) - length/2 + r),
                                     max(0., abs(ty) - width/2 + r)) > r-radius:
            return False, 'striker overlaps a rounded corner'
        return True, 'ok'


class ArmControllerNode(Node):
    def __init__(self):
        super().__init__('arm_controller_node')
        defaults = {
            'play_height_file': grip_store.DEFAULT_PATH, 'play_height_max_age_h': 6.0,
            'min_grip_unix': 0.0,
            'play.use_current_height': False,
            'play_height_tolerance': 0.0005, 'goal_deadband': 0.005, 'status_rate': 20.0,
            'play.x_min': 0.0, 'play.x_max': 0.0, 'play.y_min': 0.0, 'play.y_max': 0.0,
            'play_box.goal_corner_cut': 0.0, 'play_box.x_min': 0.0, 'play_box.x_max': 0.0,
            'play_box.y_min': 0.0, 'play_box.y_max': 0.0, 'table_registration': '',
            # The gripper holds the striker this far off the wrist axis (gripper frame, the
            # pick's centering correction). Targets and limits are for the striker CENTER.
            'pick.center_offset_x': 0.0, 'pick.center_offset_y': 0.0,
            'play.max_rotation_deg': 1.0, 'play.max_table_tilt_deg': 1.0,
            'play.strike_enabled': False, 'play.max_speed': 0.20,
            # Joint speed/accel for GAME moves only (0 = the shared velocity_scaling).
            'play.velocity_scaling': 0.0, 'play.acceleration_scaling': 0.0,
            'play.expected_driver_scaling': 0.0,
            'play.cancel_result_timeout': 1.0,
            'play.target_max_age': 0.20, 'play.dispatch_lead': 0.02,
            'play.strike_timing_tolerance': 0.04, 'strike_travel': 0.025,
            'table_boundary_file': grip_store.BOUNDARY_PATH, 'table_boundary_max_age_h': 12.0,
            'require_table_boundary': False,
            'table_length': 0.0, 'table_width': 0.0, 'paddle_radius': 0.0, 'corner_radius': 0.0,
        }
        self.p = {name: self.declare_parameter(name, default).value
                  for name, default in defaults.items()}
        p = self.p
        for name, value in p.items():
            if isinstance(value, float) and (not math.isfinite(value) or
                    (name not in ('play.x_min', 'play.x_max', 'play.y_min', 'play.y_max',
                                  'play_box.goal_corner_cut', 'play_box.x_min', 'play_box.x_max',
                                  'pick.center_offset_x', 'pick.center_offset_y',
                                  'play_box.y_min', 'play_box.y_max',
                                  'play.velocity_scaling', 'play.acceleration_scaling',
                                  'play.expected_driver_scaling',
                                  'play.dispatch_lead', 'min_grip_unix',
                                  'table_length', 'table_width', 'paddle_radius', 'corner_radius') and value <= 0)):
                raise ValueError(f'invalid {name}')
        if p['play.dispatch_lead'] < 0:
            raise ValueError('play.dispatch_lead must be nonnegative')
        if not 0 <= p['play.expected_driver_scaling'] <= 1:
            raise ValueError('play.expected_driver_scaling must be between 0 and 1')
        self.table_geometry = (p['table_length'], p['table_width'], p['paddle_radius'])
        if any(self.table_geometry) and not disk_inside_table(0, 0, *self.table_geometry):
            raise ValueError('invalid table dimensions or striker radius')

        self.arm = MoveItArm(self, monitor_play_endpoint=True)
        self.arm.cancel_result_timeout = p['play.cancel_result_timeout']
        self.joint_limits = {}
        for name in ('velocity_scaling', 'acceleration_scaling'):
            value = p['play.' + name] or self.arm.p[name]
            if not 0 < value <= 1:
                raise ValueError(f'play.{name} must be in (0, 1] or 0 to inherit')
            self.arm.p[name] = value
        if not p['play.strike_enabled']:
            speed = self.declare_parameter('play.defense.max_speed', p['play.max_speed']).value
            accel = self.declare_parameter('play.defense.acceleration_scaling',
                                           self.arm.p['acceleration_scaling']).value
            if not 0 < speed < math.inf or not 0 < accel <= 1:
                raise ValueError('Defense needs a positive finite speed and acceleration scaling in (0, 1]')
            p['play.max_speed'] = min(p['play.max_speed'], speed)
            self.arm.p['acceleration_scaling'] = min(self.arm.p['acceleration_scaling'], accel)
        self.get_logger().info(
            f"Play speed: {self.arm.p['velocity_scaling']:.0%} joint velocity, "
            f"{self.arm.p['acceleration_scaling']:.0%} acceleration, "
            f"<= {p['play.max_speed']:.2f} m/s")
        self.base_frame = self.arm.p['base_frame']
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._latest = None
        self._resume_after_ns = -1
        self._clear_reason = 'no target received'
        self._latest_received = 0.0
        self._last_stamp = None
        self._last_go = None
        self._last_strike_ns = None
        self._ready = False
        self._box_return = threading.Event()
        self._return_failed = False
        self._state = ArmStatus.STATE_DISABLED
        self._message = 'waiting for arm readiness'
        self._target = (math.nan, math.nan)
        self._target_done_ns = None
        self._previous_pose = None
        self._warm_origin = None
        self._warm_points = []
        self._warm_times = None
        self._warm_published = 0.0
        self._prepared_profiles = OrderedDict()
        self._grip_expires = 0.0
        self.limits = None
        self.offset = (0.0, 0.0)
        if not p['play.use_current_height']:
            try:
                self.load_play_limits()
            except (RuntimeError, ValueError, TypeError, KeyError, OSError) as error:
                self._message = str(error)
                self.get_logger().error(self._message)

        self.create_subscription(PaddleTarget, '/prediction/paddle_target', self.on_target, 1)
        self.create_subscription(PointStamped, '/ur7e/goal_point', self.on_manual_goal, 1)
        # The tracer starts before this publisher exists. Keep recent vetoes
        # available while the recorder and planner discover the new controller.
        self.strike_rejected_pub = self.create_publisher(
            TimeMsg, '/ur7e/rejected_strike', QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.strike_completed_pub = self.create_publisher(TimeMsg, '/ur7e/completed_strike', 10)
        self.status_pub = self.create_publisher(ArmStatus, '/ur7e/arm_status', 1)
        self.travel_pub = self.create_publisher(PlayTravelTimes, '/ur7e/play_travel_times', 1)
        self.declare_parameter('trace_timing', False)
        self.timing_pub = self.create_publisher(String, '/airhockey/timing', 20)
        self.create_timer(1 / p['status_rate'], self.publish_status)

    def current_play_grip(self):
        """Read the held wrist pose at rest without moving or writing a pickup record."""
        deadline = time.monotonic() + 8.0
        first = None
        while rclpy.ok() and time.monotonic() < deadline:
            time.sleep(0.02)
            wrist = self.transform(self.base_frame, self.arm.p['ik_link'])
            js = self.arm.joint_state()
            if wrist is not None and js is not None:
                now = self.now_ns()
                stamp = Time.from_msg(wrist.header.stamp).nanoseconds
                js_stamp = Time.from_msg(js.header.stamp).nanoseconds
                speeds = dict(zip(js.name, js.velocity))
                if (0 <= now - stamp <= 150_000_000 and 0 <= now - js_stamp <= 150_000_000 and
                        all(abs(speeds.get(name, math.inf)) <= 0.015 for name in UR_JOINT_NAMES)):
                    xyz, q = wrist.transform.translation, wrist.transform.rotation
                    point, quat = (xyz.x, xyz.y, xyz.z), (q.x, q.y, q.z, q.w)
                    if (not all(map(math.isfinite, point)) or
                            not math.isclose(math.hypot(*quat), 1.0, abs_tol=0.001)):
                        raise ValueError('Invalid live wrist pose')
                    if (first is None or math.dist(point, first[2]) > self.p['play_height_tolerance']
                            or quat_angle(quat, first[3]) > math.radians(0.25)):
                        first = (stamp, js_stamp, point, quat)
                    if min(stamp - first[0], js_stamp - first[1]) >= 200_000_000:
                        return dict(play_wrist_z=xyz.z, place_x=xyz.x, place_y=xyz.y,
                                    wrist_quat_xyzw=quat, saved_unix=time.time())
                    continue
            first = None
        raise RuntimeError('Could not read a fresh stationary wrist pose. Check joint feedback and hold the striker still.')

    def load_play_limits(self, grip=None):
        p = self.p
        # play_box (TABLE frame, from the ArUco tags) wins over play.x/y (base_link) when set.
        box = pb.from_params(lambda name: p[name])
        self.play_box = box
        box_region = None
        if box is not None:
            if not p['table_registration']:
                raise ValueError('play_box needs table_registration (base_link -> table YAML)')
            translation, rotation = pb.load_registration(p['table_registration'])
            self.registration = translation, rotation
            box_region = pb.box_in_base(box, translation, rotation)
            xs, ys = [c[0] for c in box_region], [c[1] for c in box_region]
            x_min, x_max, y_min, y_max = min(xs), max(xs), min(ys), max(ys)
        else:
            x_min, x_max = p['play.x_min'], p['play.x_max']
            y_min, y_max = p['play.y_min'], p['play.y_max']
        if not (x_min < x_max and y_min < y_max):
            raise ValueError('set play_box (table frame) or play.x_min/x_max/y_min/y_max (base_link)')
        if grip is None:
            grip = grip_store.load(p['play_height_file'], p['play_height_max_age_h'],
                                   required=('play_wrist_z', 'place_x', 'place_y', 'wrist_quat_xyzw'))
        if float(grip['saved_unix']) < p['min_grip_unix']:
            raise ValueError('the saved placement is from an older startup')
        self._grip_expires = float(grip['saved_unix']) + 3600 * p['play_height_max_age_h']
        self.play_z = float(grip['play_wrist_z']) - self.arm.p['paddle_length']
        self.play_quat = tuple(float(v) for v in grip['wrist_quat_xyzw'])
        if (len(self.play_quat) != 4 or not math.isclose(math.hypot(*self.play_quat), 1, abs_tol=0.001) or
                not math.isfinite(self.play_z)):
            raise ValueError('saved play height or wrist quaternion is invalid')
        # wrist = striker center + offset (base_link x/y), from the grip orientation
        self.offset = tool_offset_to_base(self.play_quat, p['pick.center_offset_x'],
                                          p['pick.center_offset_y'])
        if box_region is not None:     # limits are applied to the wrist: shift the box with it
            box_region = tuple((x + self.offset[0], y + self.offset[1]) for x, y in box_region)
            xs, ys = [c[0] for c in box_region], [c[1] for c in box_region]
            x_min, x_max, y_min, y_max = min(xs), max(xs), min(ys), max(ys)
        region = None
        try:
            boundary = grip_store.load(p['table_boundary_file'], p['table_boundary_max_age_h'],
                                       required=('safe',), how_to_fix='record the table boundary')
            region = tuple((float(x), float(y)) for x, y in boundary['safe'])
            if len(region) < 3 or not all(math.isfinite(v) for pair in region for v in pair):
                raise ValueError('saved table boundary is invalid')
        except RuntimeError:
            if p['require_table_boundary']:
                raise
        self.recorded_boundary = region
        if box_region is not None:
            region = box_region if region is None else pb.clip_convex(box_region, region)
            if len(region) < 3:
                raise ValueError('play_box and the recorded table boundary do not overlap')
            self.get_logger().info(
                f'Play box (table frame) x {box.x_min:+.3f}..{box.x_max:+.3f}, '
                f'y {box.y_min:+.3f}..{box.y_max:+.3f} m for the striker center; the wrist '
                f'is {math.hypot(*self.offset) * 1000:.0f} mm off it, wrist corners '
                + ', '.join(f'({x:.3f}, {y:.3f})' for x, y in region))
        limits = WorkspaceLimits(x_min, x_max, y_min, y_max,
                                 self.play_z - p['play_height_tolerance'], region)
        place = (float(grip['place_x']), float(grip['place_y']), self.play_z)
        if not all(map(math.isfinite, place)):
            raise ValueError('Invalid striker placement')
        if not limits.is_safe(*place) and box is None:
            raise ValueError('Striker placement outside the configured workspace')
        # A recorded XY is not a command. Only live wrist feedback can trigger a return.
        self.limits = self.arm.limits = limits

    def now_ns(self):
        return self.get_clock().now().nanoseconds

    def emit_trace(self, stage, frame_ns, **values):
        if frame_ns is None or not rclpy.ok() or not self.get_parameter('trace_timing').value:
            return
        try:
            self.timing_pub.publish(String(data=json.dumps({
                'stage': stage, 'frame_ns': frame_ns, 'at_ns': self.now_ns(), **values,
            })))
        except Exception:
            # Diagnostics must not interrupt action cancellation or release.
            pass

    def action_trace(self, frame_ns):
        if not self.get_parameter('trace_timing').value:
            return None
        attempt = time.monotonic_ns()
        return lambda stage, **fields: self.emit_trace(stage, frame_ns, attempt=attempt, **fields)

    def transform(self, destination, source):
        try:
            return self.tf.lookup_transform(destination, source, Time())
        except TransformException:
            return None

    def table_to_base(self):
        transform = self.transform(self.base_frame, 'table')
        if transform is not None:
            q = transform.transform.rotation
            t = transform.transform.translation
            # A fixed-height stroke assumes the table plane is level in base_link.
            if (math.isclose(math.hypot(q.x, q.y, q.z, q.w), 1, abs_tol=1e-3) and
                    all(map(math.isfinite, (t.x, t.y, t.z))) and
                    1 - 2 * (q.x*q.x + q.y*q.y) >= math.cos(math.radians(self.p['play.max_table_tilt_deg']))):
                return transform
        return None

    @staticmethod
    def transform_point(xyz, transform):
        point = PointStamped()
        point.point.x, point.point.y, point.point.z = xyz
        value = do_transform_point(point, transform).point
        return value.x, value.y, value.z

    def wrist_feedback(self):
        wrist = self.transform(self.base_frame, self.arm.p['ik_link'])
        if wrist is None or not 0 <= self.now_ns() - Time.from_msg(wrist.header.stamp).nanoseconds <= 150_000_000:
            return None
        t, r = wrist.transform.translation, wrist.transform.rotation
        point = (t.x, t.y, t.z - self.arm.p['paddle_length'])
        quat = (r.x, r.y, r.z, r.w)
        if all(map(math.isfinite, point)) and math.isclose(math.hypot(*quat), 1., abs_tol=.001):
            return point, quat
        return None

    def motion_ready(self):
        if self.arm.pending_action_reason() or not self._ready or not self.feedback_ready():
            return False
        if self.play_box is None:
            return True
        pose = self.wrist_feedback()
        if pose is None:
            return False
        if not self.limits.is_safe(*pose[0][:2], self.play_z):
            self._box_return.set()
        return not self._box_return.is_set()

    def feedback_ready(self):
        scale = self.arm.speed_scaling()
        js = self.arm.joint_state()
        if not (scale and js is not None and js.position and
                all(map(math.isfinite, js.position)) and time.time() <= self._grip_expires):
            return False
        stamp = js.header.stamp.sec * 10**9 + js.header.stamp.nanosec
        age = (self.now_ns() - stamp) * 1e-9
        return -0.025 <= age <= 0.25

    def set_goal(self, goal, clear_reason='target cleared', *, stamp_ns=None):
        with self._lock:
            stamp = goal.stamp_ns if stamp_ns is None and goal is not None else stamp_ns
            if not self._ready or self._box_return.is_set() or (stamp is not None and stamp <= self._resume_after_ns):
                return False
            self._latest = goal
            self._clear_reason = clear_reason
            self._latest_received = time.monotonic()
            self._wake.set()
        return True

    def on_target(self, msg):
        now = self.now_ns()
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        fresh_ns = min(stamp, now)  # both capture and callback must be after a command reset

        def decision(reason):
            self.emit_trace('arm_target', stamp, mode=msg.mode, reason=reason, receive_ns=now)

        def clear(reason):
            if msg.mode in STRIKE_MODES:
                self.strike_rejected_pub.publish(msg.deadline)
            decision(reason)
            self.set_goal(None, reason, stamp_ns=fresh_ns)

        if fresh_ns <= self._resume_after_ns:
            decision('frame predates recovery')
            return

        if msg.header.frame_id != 'table':
            decision('wrong frame')
            return
        age = (now - stamp) * 1e-9
        if stamp < 0 or not -0.03 <= age <= self.p['play.target_max_age']:
            decision('outside capture age limit')
            return
        if self._last_stamp is not None and stamp < self._last_stamp:
            if (now - self._last_stamp) * 1e-9 >= -0.03:
                decision('out of order')
                return
        if msg.mode == PaddleTarget.MODE_HOLD:
            with self._lock:
                if self._latest is not None and self._latest.manual:
                    decision('manual override')
                    return
            self._last_stamp = stamp
            clear('planner requested HOLD')
            return
        deadline = msg.deadline.sec * 10**9 + msg.deadline.nanosec
        if stamp == self._last_stamp:
            decision('duplicate stamp')
            return
        self._last_stamp = stamp
        if not (self.motion_ready() and all(map(math.isfinite, (msg.x, msg.y, msg.vx, msg.vy))) and
                msg.mode in (PaddleTarget.MODE_HOME, PaddleTarget.MODE_BLOCK, *STRIKE_MODES)):
            clear('arm unavailable or invalid target')
            return
        if any(self.table_geometry) and not disk_inside_table(msg.x, msg.y, *self.table_geometry):
            clear('striker would cross the table boundary')
            return
        if (deadline and deadline <= now or
                msg.mode in (PaddleTarget.MODE_BLOCK, *STRIKE_MODES) and not deadline):
            clear('missing or expired target deadline')
            return
        tf = self.table_to_base()
        if tf is None:
            clear('table transform unavailable')
            return
        x, y, _ = self.transform_point((msg.x, msg.y, 0.0), tf)
        x, y = x + self.offset[0], y + self.offset[1]       # striker center -> wrist
        goal = PlayGoal(msg.mode, (x, y, self.play_z), stamp, deadline)
        if msg.mode in STRIKE_MODES:
            speed = math.hypot(msg.vx, msg.vy)
            if not (self.p['play.strike_enabled'] and msg.committed and msg.vx > 0 and
                    0 < speed <= self.p['play.max_speed']):
                clear('invalid strike request')
                return
            ahead = self.transform_point((msg.x + msg.vx / speed, msg.y + msg.vy / speed, 0.0), tf)
            ahead = (ahead[0] + self.offset[0], ahead[1] + self.offset[1], ahead[2])
            norm = math.hypot(ahead[0] - x, ahead[1] - y)
            if not norm > 0:
                clear('invalid strike request')
                return
            goal = PlayGoal(msg.mode, goal.point, stamp, deadline,
                            ((ahead[0] - x) / norm, (ahead[1] - y) / norm), speed)
        if self.limits.is_safe(*goal.point):
            decision('accepted' if self.set_goal(goal, stamp_ns=fresh_ns) else 'discarded during recovery')
        else:
            clear('target outside play box')

    def on_manual_goal(self, msg):
        received_ns = self.now_ns()
        stamp = Time.from_msg(msg.header.stamp).nanoseconds
        if stamp and stamp <= self._resume_after_ns:
            return
        if not self.motion_ready():
            return
        xyz = (msg.point.x, msg.point.y, msg.point.z)
        if msg.header.frame_id not in ('', self.base_frame):
            tf = self.transform(self.base_frame, msg.header.frame_id)
            if tf is None:
                return
            xyz = self.transform_point(xyz, tf)
        point = (xyz[0] + self.offset[0], xyz[1] + self.offset[1], self.play_z)   # striker -> wrist
        if self.limits.is_safe(*point):
            self.set_goal(PlayGoal(PaddleTarget.MODE_BLOCK, point,
                                   min(stamp, received_ns) if stamp else received_ns, manual=True))

    def latest_matching(self, goal):
        return self.check_latest_goal(goal)[0]

    def endpoint_on_approach(self, endpoint, updated, now_ns):
        """Is the checked endpoint on the way from the measured wrist to the revision?"""
        wrist = self.transform(self.base_frame, self.arm.p['ik_link'])
        if wrist is None:
            return False
        age = (now_ns - Time.from_msg(wrist.header.stamp).nanoseconds) * 1e-9
        if not -0.025 <= age <= 0.25:
            return False
        pos = wrist.transform.translation
        dx, dy = endpoint[0] - pos.x, endpoint[1] - pos.y
        ex, ey = updated[0] - endpoint[0], updated[1] - endpoint[1]
        # A positive dot product puts the projection between the wrist and new target.
        # The cross product divided by the chord length is the perpendicular distance.
        return (dx * ex + dy * ey > 0 and
                abs(dx * ey - dy * ex) <= self.p['goal_deadband'] * math.hypot(dx + ex, dy + ey))

    def check_latest_goal(self, goal):
        with self._lock:
            latest, received, cleared = self._latest, self._latest_received, self._clear_reason
        if latest is None:
            return None, cleared
        if not self.motion_ready():
            return None, 'arm feedback or grip is no longer ready'
        if goal.manual or latest.manual:
            return (latest, '') if latest == goal else (None, 'manual target replaced')
        # A ready-position move can already be heading to the first block.
        # Its destination must cover the new target and the shot must still be live.
        if latest.mode != goal.mode and not (goal.mode == PaddleTarget.MODE_HOME
                                             and latest.mode == PaddleTarget.MODE_BLOCK):
            return None, f'planner changed mode from {goal.mode} to {latest.mode}'
        now = self.now_ns()
        tolerance = 2 * self.p['goal_deadband']
        if latest.mode == PaddleTarget.MODE_BLOCK:
            # A correction still under the striker face can finish on this path.
            # The worker picks up the newest target afterwards at the usual deadband.
            tolerance = max(tolerance, self.p['paddle_radius'])
        if self.table_to_base() is None:
            return None, 'table transform unavailable'
        if (time.monotonic() - received > self.p['play.target_max_age'] or
                not -0.03 <= (now - latest.stamp_ns) * 1e-9 <= self.p['play.target_max_age']):
            return None, 'target update stale'
        if latest.deadline_ns and latest.deadline_ns <= now:
            return None, 'puck crossing deadline passed'
        if math.dist(latest.point, goal.point) > tolerance:
            if (goal.mode not in (PaddleTarget.MODE_HOME, PaddleTarget.MODE_BLOCK) or
                    not self.endpoint_on_approach(goal.point, latest.point, now)):
                return None, 'target shifted beyond retarget tolerance'
        if goal.mode == PaddleTarget.MODE_DRIVE and latest.deadline_ns != goal.deadline_ns:
            return None, 'parked puck shot replaced'
        if goal.mode in STRIKE_MODES and (
                math.dist(goal.direction, latest.direction) > 0.08 or
                abs(goal.speed - latest.speed) > 0.015):
            return None, 'strike direction or speed changed'
        return latest, ''

    def move_to_goal(self, goal, max_rotation):
        stop_reason = ''

        def current():
            nonlocal stop_reason
            latest, reason = self.check_latest_goal(goal)
            if latest is None and not stop_reason:
                stop_reason = reason
                self.emit_trace('play_guard_stop', goal.stamp_ns, reason=reason, mode=goal.mode)
            return latest is not None

        ok, why = self.move_to(goal.point, max_rotation, current, goal.stamp_ns,
                               xy_tolerance=0.001 if goal.manual else self.p['goal_deadband'])
        return ok, why if ok else (stop_reason or why)

    def checked_path(self, point, max_rotation, guard, frame_ns, *, return_path=None):
        inverse = self.transform('table', self.base_frame) if any(self.table_geometry) else None
        if any(self.table_geometry) and (inverse is None or self.table_to_base() is None):
            return None, [], 'missing valid table transform for striker clearance'

        def footprint(base_point):           # base_point = wrist: check the striker itself
            x, y, _ = self.transform_point((base_point[0] - self.offset[0],
                                            base_point[1] - self.offset[1], base_point[2]), inverse)
            return disk_inside_table(x, y, *self.table_geometry)

        started = time.monotonic_ns()
        traj, why = self.arm.plan_tool_to(*point, self.play_quat, joint_fallback=False, guard=guard)
        self.emit_trace('moveit_plan', frame_ns, processing_ns=time.monotonic_ns() - started,
                        success=traj is not None)
        if traj is None:
            return None, [], why
        samples = []
        started = time.monotonic_ns()
        ok, why = self.arm.check_trajectory(traj, quat=self.play_quat,
                                            max_rotation=max_rotation, samples=samples, guard=guard,
                                            footprint=footprint if inverse is not None else None,
                                            path_limits=return_path)
        self.emit_trace('fk_validation', frame_ns, processing_ns=time.monotonic_ns() - started,
                        success=ok, samples=len(samples))
        if not ok:
            return None, [], why
        # MoveIt has just collision-checked this start and path and the wrist/striker
        # checks above used the current transforms. Only reuse timing for identical
        # joints, derivatives, times and FK samples. The current header goes on dispatch.
        key = None
        if frame_ns is None or self._prepared_profiles:
            key = (serialize_message(JointTrajectory(joint_names=traj.joint_names, points=traj.points)),
                   tuple(samples))
        cached = self._prepared_profiles.get(key)
        if cached is not None and return_path is None:
            timed = deserialize_message(cached[0], JointTrajectory)
            timed.header = traj.header
            self.emit_trace('prepared_profile_hit', frame_ns)
            self.emit_trace('play_retime', frame_ns, original_ns=round(samples[-1][0] * 1e9),
                            nominal_ns=round(cached[1][-1][0] * 1e9))
            return timed, list(cached[1]), why
        speed = peak_cartesian_speed(samples)
        if speed is None:
            return None, [], 'MoveIt returned no timed path segment'
        speed_limit = self.p['play.max_speed']
        if return_path is not None:
            speed_limit = min(speed_limit, 0.02)
        stretch = max(speed / speed_limit, joint_time_stretch(
            traj, self.joint_limits, self.arm.p['velocity_scaling'], self.arm.p['acceleration_scaling']))
        original = samples[-1][0]
        self.arm.slow_down(traj, original * stretch)
        samples = [(p.time_from_start.sec + p.time_from_start.nanosec * 1e-9, xyz)
                   for p, (_, xyz) in zip(traj.points, samples)]
        self.emit_trace('play_retime', frame_ns, original_ns=round(original * 1e9),
                        nominal_ns=round(samples[-1][0] * 1e9))
        if frame_ns is None:
            self._prepared_profiles[key] = (serialize_message(traj), tuple(samples))
            if len(self._prepared_profiles) > 24:
                self._prepared_profiles.popitem(last=False)
        return traj, samples, why

    def warm_next_block(self, goal, max_rotation):
        """Plan one candidate without executing it while the striker waits at HOME."""
        if self.play_box is None or goal.mode != PaddleTarget.MODE_HOME or goal.manual:
            return

        def idle():
            with self._lock:
                latest = self._latest
            js = self.arm.joint_state()
            return (rclpy.ok() and self.motion_ready() and latest is not None and not latest.manual
                    and latest.mode == PaddleTarget.MODE_HOME
                    and 0 <= self.now_ns() - latest.stamp_ns < self.p['play.target_max_age'] * 1e9
                    and math.dist(latest.point, goal.point) < self.p['goal_deadband']
                    and js is not None and len(js.velocity) == len(js.name) and bool(js.name)
                    and all(abs(v) < .015 for v in js.velocity))

        if not idle():
            return
        wrist = self.transform(self.base_frame, self.arm.p['ik_link'])
        inverse = self.transform('table', self.base_frame)
        forward = self.table_to_base()
        if (wrist is None or inverse is None or forward is None or
                not 0 <= self.now_ns() - Time.from_msg(wrist.header.stamp).nanoseconds < 100_000_000):
            return
        xyz = wrist.transform.translation
        origin = self.transform_point((xyz.x - self.offset[0], xyz.y - self.offset[1], self.play_z), inverse)[:2]
        if self._warm_origin is None or math.dist(origin, self._warm_origin) > .002:
            self._warm_origin = origin
            self._warm_points = self.play_box.warm_targets(origin)
            self._warm_times = PlayTravelTimes(origin_x=origin[0], origin_y=origin[1])
            self._warm_times.header.frame_id = 'table'
        if self._warm_points:
            target = self._warm_points[0]
            x, y, _ = self.transform_point((*target, 0.0), forward)
            point = (x + self.offset[0], y + self.offset[1], self.play_z)
            traj, samples, _ = self.checked_path(point, max_rotation, idle, None)
            if not idle():
                return
            self._warm_points.pop(0)
            if traj is None:
                return
            self._warm_times.target_x.append(target[0])
            self._warm_times.target_y.append(target[1])
            self._warm_times.duration.append(samples[-1][0])
        elif time.monotonic() - self._warm_published < 0.5:
            return
        self._warm_times.header.stamp = self.get_clock().now().to_msg()
        self.travel_pub.publish(self._warm_times)
        self._warm_published = time.monotonic()

    def move_to(self, point, max_rotation, guard, frame_ns, xy_tolerance=0.001):
        wrist = self.transform(self.base_frame, self.arm.p['ik_link'])
        if wrist is not None:
            xyz = wrist.transform.translation
            q = wrist.transform.rotation
            actual_z = xyz.z - self.arm.p['paddle_length']
            age = (self.now_ns() - Time.from_msg(wrist.header.stamp).nanoseconds) * 1e-9
            self.emit_trace('play_start_pose', frame_ns, tf_age_ms=age * 1000,
                            xy_error_mm=1000 * math.hypot(xyz.x - point[0], xyz.y - point[1]),
                            z_error_mm=1000 * (actual_z - point[2]),
                            rotation_error_deg=math.degrees(quat_angle((q.x, q.y, q.z, q.w), self.play_quat)))
            if (-0.025 <= age <= 0.25 and
                    math.hypot(xyz.x - point[0], xyz.y - point[1]) <= xy_tolerance and
                    abs(actual_z - point[2]) <= self.p['play_height_tolerance'] and
                    self.limits.is_safe(xyz.x, xyz.y, actual_z) and
                    math.isclose(math.hypot(q.x, q.y, q.z, q.w), 1.0, abs_tol=1e-3) and
                    quat_angle((q.x, q.y, q.z, q.w), self.play_quat) <= max_rotation):
                return True, 'already at position'
        traj, samples, why = self.checked_path(point, max_rotation, guard, frame_ns)
        if traj is None or not guard():
            return False, f'play path unavailable or target expired: {why}'
        scale = self.arm.speed_scaling()
        if not scale:
            return False, 'no active speed scaling feedback'
        duration = samples[-1][0]
        expected_ns = round(duration / scale * 1e9)
        self.emit_trace('play_execution_estimate', frame_ns, expected_ns=expected_ns, speed_scaling=scale)
        self._target_done_ns = self.now_ns() + expected_ns
        try:
            ok = self.arm.execute(traj, guard=guard, trace=self.action_trace(frame_ns), stopped_play_move=True)
            return ok, 'target reached' if ok else 'play movement stopped'
        finally:
            self._target_done_ns = None

    def strike(self, goal, max_rotation):
        x, y, z = goal.point
        dx, dy = goal.direction
        travel = self.p['strike_travel']
        start, end = (x - dx*travel, y - dy*travel, z), (x + dx*travel, y + dy*travel, z)
        on_ready = goal.mode == PaddleTarget.MODE_DRIVE

        def current():
            return self.latest_matching(goal) is not None

        wrist = self.transform(self.base_frame, self.arm.p['ik_link'])
        direct = False
        if wrist is not None:
            age = (self.now_ns() - Time.from_msg(wrist.header.stamp).nanoseconds) * 1e-9
            pos = wrist.transform.translation
            actual_z = pos.z - self.arm.p['paddle_length']
            fresh = (-0.025 <= age <= 0.25 and abs(actual_z - z) <= self.p['play_height_tolerance']
                     and self.limits.is_safe(pos.x, pos.y, actual_z))
            direct = fresh and on_strike_line((pos.x, pos.y), goal.point, goal.direction)
            if fresh and (on_ready or not direct):
                # The previous positioning move can coast while it is canceled.
                # Aim the checked stroke from where the wrist actually stopped.
                ax, ay = x-pos.x, y-pos.y
                length = math.hypot(ax, ay)
                direct = length >= .4*travel and ax*dx+ay*dy >= .95*length
                if direct:
                    dx, dy = ax/length, ay/length
            if direct:
                follow = follow_through_distance(goal.point, (dx, dy), math.hypot(x-pos.x, y-pos.y),
                                                 travel, lambda ex, ey: self.limits.is_safe(ex, ey, z))
                end = (x+dx*follow, y+dy*follow, z)
        if not self.limits.is_safe(*end):
            return False, 'follow-through outside measured workspace'
        if on_ready and not direct:
            return False, 'current wrist no longer aligned with parked puck'
        if not direct:
            if not self.limits.is_safe(*start):
                return False, 'strike staging point outside measured workspace'
            ok, why = self.move_to(start, max_rotation, current, goal.stamp_ns)
            if not ok:
                return False, f'strike staging stopped: {why}'
        traj, samples, why = self.checked_path(end, max_rotation, current, goal.stamp_ns)
        if traj is None or not current():
            return False, f'strike path unavailable or target expired: {why}'
        if any(abs(xyz[2] - z) > self.p['play_height_tolerance'] for _, xyz in samples):
            return False, 'strike path leaves the saved playing height'
        timing = contact_timing(samples, goal.point, (dx, dy))
        if timing is None:
            return False, f'strike path did not pass the contact check: {why}'
        scale = self.arm.speed_scaling()
        if not scale:
            return False, 'no active speed scaling feedback'
        contact, speed, _ = timing
        joint_stretch = 1.
        # Only reshape a full joint spline with known limits. Otherwise keep
        # the conservative timing already established by checked_path.
        if (self.joint_limits and all(name in self.joint_limits for name in traj.joint_names)
                and all(len(pt.velocities) == len(traj.joint_names) for pt in traj.points)):
            samples = ramp_into_contact(traj, samples, contact)
            joint_stretch = joint_time_stretch(traj, self.joint_limits, self.arm.p['velocity_scaling'],
                                               self.arm.p['acceleration_scaling'])
            contact, speed, _ = contact_timing(samples, goal.point, (dx, dy))
        stretch = max(joint_stretch, speed * scale / goal.speed)
        impact_speed = speed * scale / stretch
        self.emit_trace('strike_path', goal.stamp_ns, single_motion=direct,
                        nominal_contact_s=contact, available_contact_mps=speed * scale,
                        requested_contact_mps=goal.speed, planned_contact_mps=impact_speed)
        duration = samples[-1][0] * stretch
        self.arm.slow_down(traj, duration)
        if impact_speed < (.65 if on_ready else .9) * goal.speed:
            return False, 'planned strike cannot reach the modeled contact speed'

        while rclpy.ok():
            latest = self.latest_matching(goal)
            if latest is None:
                return False, 'strike target expired before dispatch'
            now = self.now_ns()
            delay = ((latest.deadline_ns - now) * 1e-9 - contact * stretch / scale -
                     self.p['play.dispatch_lead'])
            tolerance = 0. if on_ready else self.p['play.strike_timing_tolerance']
            if delay < -tolerance:
                return False, 'planned strike would arrive too late'
            if delay <= 0 or on_ready:
                break
            time.sleep(min(0.01, delay))
        else:
            return False, 'strike interrupted'

        deadline_ns = latest.deadline_ns
        contact_ns = (now + round((self.p['play.dispatch_lead'] + contact*stretch/scale)*1e9)
                      if on_ready else deadline_ns)
        finish_ns = contact_ns + round((duration - contact * stretch) / scale * 1e9 + 1e8)

        committed = False

        def follow_through():
            nonlocal committed
            current_scale = self.arm.speed_scaling()
            now = self.now_ns()
            if (not self.motion_ready() or not current_scale or
                    abs(current_scale - scale) > 0.02 or now > finish_ns):
                return False
            if now >= contact_ns:
                # After contact the trajectory has already been checked through
                # its bounded endpoint. The prediction normally expires here.
                return True
            if committed:
                return True
            updated = self.latest_matching(goal)
            if (updated is None or
                    abs(updated.deadline_ns - deadline_ns) * 1e-9 > self.p['play.strike_timing_tolerance']):
                return False
            # The striker itself can hide or deflect the puck just before the
            # predicted timestamp. Latch only after *measured* final approach.
            if contact_ns - now <= 100_000_000:
                pose = self.wrist_feedback()
                if pose is not None:
                    ax, ay, az = pose[0]
                    committed = (math.hypot(x-ax, y-ay) <= .018 and
                                 abs(az-z) <= self.p['play_height_tolerance'])
            return True

        completed = self.arm.execute(traj, guard=follow_through, trace=self.action_trace(goal.stamp_ns))
        return completed, 'strike trajectory completed' if completed else 'strike trajectory interrupted'

    def publish_status(self):
        msg = ArmStatus()
        now = self.get_clock().now()
        msg.header.stamp, msg.header.frame_id = now.to_msg(), 'table'
        msg.state = self._state if self.motion_ready() else ArmStatus.STATE_DISABLED
        msg.speed_scaling = self.arm.speed_scaling() or 0.0
        msg.message = self.arm.pending_action_reason() or self._message
        msg.paddle_x = msg.paddle_y = msg.paddle_vy = msg.time_to_target = math.nan
        msg.target_x = msg.target_y = math.nan
        done = self._target_done_ns
        if done is not None:
            msg.time_to_target = max(0.0, (done - now.nanoseconds) * 1e-9)
        tf = self.transform('table', self.base_frame)
        wrist = self.transform(self.base_frame, self.arm.p['ik_link'])
        if tf is not None and wrist is not None and self.limits is not None:
            xyz = wrist.transform.translation
            x, y, _ = self.transform_point((xyz.x - self.offset[0], xyz.y - self.offset[1],
                                            self.play_z), tf)     # report the striker center
            stamp_ns = Time.from_msg(wrist.header.stamp).nanoseconds
            if -0.025 <= (now.nanoseconds - stamp_ns) * 1e-9 <= 0.25:
                msg.paddle_x, msg.paddle_y = x, y
                if self._previous_pose is not None:
                    old_t, old_y = self._previous_pose
                    dt = (stamp_ns - old_t) * 1e-9
                    if 0 < dt <= 0.25:
                        msg.paddle_vy = (y - old_y) / dt
                self._previous_pose = (stamp_ns, y)
                if all(map(math.isfinite, self._target)):
                    msg.target_x, msg.target_y, _ = self.transform_point(
                        (self._target[0] - self.offset[0], self._target[1] - self.offset[1],
                         self.play_z), tf)
        self.status_pub.publish(msg)

    def recover_commands(self, frame_ns, reason):
        started = time.monotonic()
        with self._lock:
            self._ready = False
            self._latest = self._last_go = self._last_strike_ns = None
            self._latest_received = 0.0
            self._wake.clear()
        self._target = (math.nan, math.nan)
        self._target_done_ns = self._warm_origin = None
        self._prepared_profiles.clear()
        self._state = ArmStatus.STATE_DISABLED
        self._message = 'Cleared play targets. Checking previous trajectory.'
        uuid = self.arm.pending_goal_id()
        self.get_logger().warn(f'{self._message} {reason} (goal {uuid})')
        self.emit_trace('play_recovery_started', frame_ns, reason=reason, goal_id=uuid)
        try:
            ok, detail = self.arm.recover_play_action(self.feedback_ready)
        except Exception as exc:
            ok, detail = False, f'controller recovery error: {exc}'
        if ok:
            with self._lock:
                self._resume_after_ns = self.now_ns()
                self._ready = True
            self._state = ArmStatus.STATE_IDLE
            self._message = f'{detail}. Waiting for a fresh target.'
            self.get_logger().info(self._message)
        else:
            self._message = f'Ending defense round: {detail}.'
            self.get_logger().error(self._message)
        self.emit_trace('play_recovery_completed' if ok else 'play_recovery_failed', frame_ns,
                        reason=detail, goal_id=uuid, elapsed_ms=round((time.monotonic() - started) * 1000))
        return ok

    def return_to_box(self, start, max_rotation):
        """One checked correction. The worker owns this action until its result."""
        if not self.play_box or not all(self.table_geometry):
            raise ValueError('registered play box and physical table dimensions required')
        if 2 * (self.play_quat[0]**2 + self.play_quat[1]**2) - 1 < math.cos(max_rotation):
            raise ValueError('return requires an upright striker')
        inner = inset_convex(self.limits.region, .002)
        if len(inner) < 3:
            raise ValueError('no interior placement with 2 mm clearance')
        end = nearest_in_convex(inner, *start)
        path = BoxReturnPath(start, end, self.play_z, self.p['play_height_tolerance'],
                             self.offset, self.registration, self.table_geometry,
                             self.p['corner_radius'], self.recorded_boundary, self.play_box)
        if math.dist(start, end) < .0001:
            raise ValueError('invalid return distance')
        frame = self.now_ns()
        furthest = 0.

        def guard():
            nonlocal furthest
            pose = self.wrist_feedback()
            table = self.table_to_base()
            if (not rclpy.ok() or not self.feedback_ready() or self.arm.pending_action_reason()
                    or not self.arm.program_running_normally() or pose is None or table is None):
                return False
            t, q = table.transform.translation, table.transform.rotation
            if (math.dist((t.x,t.y,t.z), self.registration[0]) > .0001 or
                    quat_angle((q.x,q.y,q.z,q.w), self.registration[1]) > .0001):
                return False
            xyz, quat = pose
            progress = path.progress(xyz)
            if (progress < furthest - .0003 or not path.check(*xyz)[0] or
                    quat_angle(quat, self.play_quat) > max_rotation):
                return False
            furthest = max(furthest, progress)
            return True

        if not guard():
            raise ValueError('return start, driver feedback or table clearance could not be verified')
        self._target = end
        self.get_logger().info(f'Returning {math.dist(start, end)*1000:.1f} mm to the nearest '
                               'play-box position with 2 mm clearance.')
        traj, samples, why = self.checked_path((*end, self.play_z), max_rotation, guard,
                                               frame, return_path=path)
        if traj is None:
            raise ValueError(why)
        furthest_planned = 0.
        for _, xyz in samples:
            progress = path.progress(xyz)
            if progress < furthest_planned - .0001:
                raise ValueError('planned return reverses direction')
            furthest_planned = max(furthest_planned, progress)
        if (math.dist(samples[-1][1][:2], end) > .0005 or
                not self.limits.is_safe(*samples[-1][1])):
            raise ValueError('planned return does not finish inside the play box')
        pose = self.wrist_feedback()
        if pose is None or math.dist(pose[0][:2], start) > .0003 or not guard():
            raise ValueError('wrist moved before return dispatch')
        if not self.arm.execute(traj, guard=guard, trace=self.action_trace(frame), stopped_play_move=True):
            raise RuntimeError('box return action stopped')

    def handle_box_return(self, max_rotation):
        # Stop admitting play before clearing the queue. A failed return never
        # dispatches again on the next puck frame or while an action is unresolved.
        with self._lock:
            self._ready = False
            self._latest = self._last_go = None
        if self.arm.pending_action_reason() or not self.feedback_ready():
            return
        if self._return_failed:
            pose = self.wrist_feedback()
            if pose is None or not self.limits.is_safe(*pose[0]) or not self.arm.program_running_normally():
                return
        try:
            grip = self.current_play_grip()
            start = (grip['place_x'], grip['place_y'])
            if not self.limits.is_safe(*start, self.play_z):
                if self._return_failed:
                    return
                self._message = 'Returning to the play box. Puck commands are paused.'
                self.get_logger().warn(self._message)
                self.emit_trace('box_return_started', self.now_ns(), wrist_xy=start)
                self._state = ArmStatus.STATE_MOVING
                self.return_to_box(start, max_rotation)
                grip = self.current_play_grip()
            z = grip['play_wrist_z'] - self.arm.p['paddle_length']
            if (not self.limits.is_safe(grip['place_x'], grip['place_y'], z)
                    or abs(z-self.play_z) > self.p['play_height_tolerance']
                    or quat_angle(grip['wrist_quat_xyzw'], self.play_quat) > max_rotation
                    or not self.arm.program_running_normally() or not self.feedback_ready()):
                raise ValueError('stationary playing pose inside the box not confirmed')
        except (ValueError, RuntimeError) as error:
            self._message = f'Box return paused: {error}. Check the station before retrying.'
            self._state = ArmStatus.STATE_FAULT
            if not self._return_failed:
                self.get_logger().error(self._message)
                self.emit_trace('box_return_failed', self.now_ns(), reason=str(error))
            self._return_failed = True
            return
        self._warm_origin = self._target_done_ns = self._last_strike_ns = None
        self._prepared_profiles.clear()
        self._return_failed = False
        self._message = 'Back inside the play box. Waiting for a new puck frame.'
        self._state = ArmStatus.STATE_IDLE
        with self._lock:
            self._resume_after_ns = self.now_ns()
            self._box_return.clear()
            self._ready = True
        self.get_logger().info(self._message)
        self.emit_trace('box_return_completed', self._resume_after_ns)

    def worker_loop(self):
        if self.p['play.use_current_height']:
            try:
                grip = self.current_play_grip()
                self.load_play_limits(grip)
            except (RuntimeError, ValueError, TypeError, KeyError, OSError) as error:
                self.get_logger().error(f'Gameplay startup stopped: {error}')
                raise SystemExit(1) from error
            self.get_logger().info(f"Using current wrist z {grip['play_wrist_z']:.4f} m in {self.base_frame} for this round.")
        if self.limits is None:
            self.get_logger().error(f'Gameplay startup stopped: {self._message}')
            raise SystemExit(1)
        if self.arm.wait_until_ready(timeout=30.0):
            self.joint_limits = self.arm.joint_motion_limits()
            if not self.joint_limits:
                self.get_logger().warn('MoveIt joint limits unavailable; applying conservative full-path scaling')
            self._ready = (self.arm.trajectory_controller_active() or
                           (self.arm.activate_trajectory_controller() and
                            self.arm.trajectory_controller_active()))
        self._state = ArmStatus.STATE_IDLE
        self._message = 'ready' if self._ready else 'trajectory controller inactive'
        scale = self.arm.speed_scaling()
        if scale:
            self.get_logger().info(f'UR speed scaling {scale:.0%}. Each nominal second of play '
                                   f'motion takes {1 / scale:.1f} s at this setting.')
            expected = self.p['play.expected_driver_scaling']
            if expected and abs(expected - scale) > 0.01:
                self.get_logger().warn(f'Supervised play expects {expected:.0%} driver scaling; '
                                       f'feedback is {scale:.0%}. Check the pendant and driver status.')
        max_rotation = math.radians(self.p['play.max_rotation_deg'])
        while rclpy.ok():
            self._wake.wait(0.05)
            self._wake.clear()
            ready = self.motion_ready()
            if self._box_return.is_set():
                self.handle_box_return(max_rotation)
                continue
            if not ready:
                continue
            with self._lock:
                goal = self._latest
            if goal is None or self.latest_matching(goal) is None:
                self._last_go = None
                continue
            strike = goal.mode in STRIKE_MODES
            if strike and self._last_strike_ns is not None and abs(goal.deadline_ns - self._last_strike_ns) < 120_000_000:
                continue
            if (not strike and self._last_go is not None and
                    math.dist(goal.point, self._last_go) < self.p['goal_deadband']):
                self.emit_trace('play_skip', goal.stamp_ns, reason='within previous goal deadband')
                self.warm_next_block(goal, max_rotation)
                continue

            self._warm_origin = None
            self._state, self._target = ArmStatus.STATE_MOVING, goal.point[:2]
            if strike:
                self._last_strike_ns = goal.deadline_ns
                self._last_go = None
                ok, why = self.strike(goal, max_rotation)
                outcome = self.strike_completed_pub if ok else self.strike_rejected_pub
                outcome.publish(Time(nanoseconds=goal.deadline_ns).to_msg())
            else:
                ok, why = self.move_to_goal(goal, max_rotation)
                self._last_go = goal.point if ok else None
            self._state = ArmStatus.STATE_AT_TARGET if ok and not strike else ArmStatus.STATE_IDLE
            pending = self.arm.pending_action_reason()
            why = pending or why
            self.emit_trace('play_outcome', goal.stamp_ns, mode=goal.mode, success=ok, reason=why)
            self._message = why
            if not ok:
                self.get_logger().warn(why, throttle_duration_sec=1.0)
            if pending and rclpy.ok() and not self.recover_commands(goal.stamp_ns, pending):
                raise SystemExit(1)


def main(args=None):
    rclpy.init(args=args)
    node = ArmControllerNode()
    executor, _ = spin_in_background(node)
    try:
        node.worker_loop()
    except KeyboardInterrupt:
        pass
    finally:
        node.arm.cancel()
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
