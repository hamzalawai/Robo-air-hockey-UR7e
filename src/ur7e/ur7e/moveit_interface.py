"""MoveIt-backed arm interface: "move the paddle to (x, y, z)".

Same pipeline as lab 5 / lab 7:

    paddle goal (base_link)
      -> safety.check / clamp
      -> plan   a) /compute_cartesian_path  straight line (default; keeps the paddle level)
                b) /compute_ik + /plan_kinematic_path  joint-space fallback
      -> FK check of the planned path (/compute_fk) against the safety box
      -> execute on /scaled_joint_trajectory_controller/follow_joint_trajectory

THREADING RULE: every public method here BLOCKS until its ROS call finishes.
Only call them from a thread that is NOT spinning the node (see
``spin_in_background``). That lets the same class back a one-shot CLI script
and a long-running node without nested ``spin_until_future_complete`` calls.

Paddle geometry: the IK link is ``wrist_3_link`` pointing straight down, and the
paddle's bottom is ``paddle_length`` meters below it, so
``wrist_z = paddle_z + paddle_length``.
"""

import math
import threading
import time
import uuid
from typing import Optional, Sequence, Tuple
from xml.etree import ElementTree

import rclpy
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile

from builtin_interfaces.msg import Duration as DurationMsg
from action_msgs.msg import GoalStatus
from action_msgs.srv import CancelGoal
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTrajectoryControllerState
from controller_manager_msgs.srv import ListControllers, SwitchController
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes
from moveit_msgs.srv import GetCartesianPath, GetMotionPlan, GetPositionFK, GetPositionIK
from rcl_interfaces.srv import GetParameters
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from unique_identifier_msgs.msg import UUID
from ur_dashboard_msgs.msg import SafetyMode

from ur7e import constants as C
from ur7e.pick_math import quat_angle
from ur7e.safety import WorkspaceLimits, valid_joint_trajectory

# Parameter defaults (override in config/ur7e.yaml)
ARM_PARAMS = {
    'planning_group': C.PLANNING_GROUP,
    'base_frame': C.BASE_FRAME,
    'ik_link': C.IK_LINK,
    'paddle_length': 0.15,            # m, wrist_3_link origin -> paddle bottom. TODO measure
    'velocity_scaling': 0.2,          # 0..1 of joint limits (start slow!)
    'acceleration_scaling': 0.2,
    'planning_time': 2.0,             # s
    'planner_id': 'RRTConnectkConfigDefault',
    'ik_timeout': 1.0,                # s
    'cartesian_max_step': 0.005,      # m between Cartesian waypoints
    'cartesian_min_fraction': 0.99,   # reject partial Cartesian paths
    'joint_fallback': True,           # try IK + joint plan if Cartesian fails
    'fk_check_stride': 5,             # FK-check every Nth trajectory point (+ the last)
    'service_timeout': 5.0,           # s
}


def spin_in_background(node) -> Tuple[MultiThreadedExecutor, threading.Thread]:
    """Spin ``node`` in a daemon thread so the caller's thread can block on MoveItArm."""
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    return executor, thread


TERMINAL_STATUSES = (GoalStatus.STATUS_SUCCEEDED, GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_CANCELED)
CANCEL_UNNECESSARY = (*TERMINAL_STATUSES, GoalStatus.STATUS_CANCELING)


class MoveItArm:
    def __init__(self, node, limits: Optional[WorkspaceLimits] = None, *, monitor_play_endpoint=False):
        self.node = node
        self.log = node.get_logger()
        self.limits = limits or WorkspaceLimits.from_node(node)
        # Homing moves only (see home_arm.homing): check a trajectory point only where the
        # tool is moving DOWN; rising/level points (and the start, where the arm already
        # is) are not checked. Every point is FK'd so no descent is skipped by the stride.
        self.check_descending_only = False

        for name, default in ARM_PARAMS.items():
            if not node.has_parameter(name):
                node.declare_parameter(name, default)
        self.p = {name: node.get_parameter(name).value for name in ARM_PARAMS}

        self._js: Optional[JointState] = None
        self._js_lock = threading.Lock()
        self._goal_handle = None
        self._unresolved_goal = None
        self._unresolved_action = None
        self._cancel_endpoint = None
        self._last_replacement = -math.inf
        self._superseded_result = None
        self._submitted_id = self._play_cancel_client = None
        self.cancel_result_timeout = self.p['service_timeout']
        self._controller_state = None
        self.wrist_chain = None
        if monitor_play_endpoint:
            self._play_cancel_client = node.create_client(CancelGoal, C.TRAJECTORY_ACTION + '/_action/cancel_goal')
            self._safety_mode = self._program_running = None
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            node.create_subscription(SafetyMode, '/io_and_status_controller/safety_mode',
                                     lambda msg: setattr(self, '_safety_mode', msg.mode), latched)
            node.create_subscription(Bool, '/io_and_status_controller/robot_program_running',
                                     lambda msg: setattr(self, '_program_running', msg.data), latched)
            node.create_subscription(JointTrajectoryControllerState,
                                     f'/{C.TRAJECTORY_CONTROLLER}/controller_state',
                                     self._on_controller_state, 1)
        node.create_subscription(JointState, '/joint_states', self._on_joint_state, 10)
        # Pendant speed slider (percent). The scaled controller runs the trajectory this
        # much slower, so execution timeouts must account for it.
        self._scaling_sample = None
        node.create_subscription(Float64, C.SPEED_SCALING_TOPIC, self._on_scaling, 10)

        self.ik_client = node.create_client(GetPositionIK, C.IK_SERVICE)
        self.fk_client = node.create_client(GetPositionFK, C.FK_SERVICE)
        self.plan_client = node.create_client(GetMotionPlan, C.PLAN_SERVICE)
        self.cart_client = node.create_client(GetCartesianPath, C.CARTESIAN_SERVICE)
        self.switch_client = node.create_client(SwitchController, C.SWITCH_CONTROLLER_SERVICE)
        self.controllers_client = node.create_client(ListControllers, '/controller_manager/list_controllers')
        self.traj_client = ActionClient(node, FollowJointTrajectory, C.TRAJECTORY_ACTION)

    # ================================================================ helpers
    def _on_joint_state(self, msg: JointState):
        with self._js_lock:
            self._js = msg

    def _on_controller_state(self, msg):
        self._controller_state = msg

    def _on_scaling(self, msg: Float64):
        if math.isfinite(msg.data) and 0 <= msg.data <= 100:
            self._scaling_sample = (msg.data / 100.0, time.monotonic())
        else:
            self._scaling_sample = None

    def speed_scaling(self, max_age=0.3):
        sample = self._scaling_sample
        return sample[0] if sample and time.monotonic() - sample[1] <= max_age else None

    def joint_state(self) -> Optional[JointState]:
        with self._js_lock:
            return self._js

    def joint_motion_limits(self):
        """Read the active MoveIt velocity and acceleration limits once at play startup."""
        fields = ('has_velocity_limits', 'max_velocity', 'has_acceleration_limits', 'max_acceleration')
        names = ['robot_description'] + [
            f'robot_description_planning.joint_limits.{joint}.{field}'
            for joint in C.UR_JOINT_NAMES for field in fields]
        client = self.node.create_client(GetParameters, '/move_group/get_parameters')
        try:
            res = self._call(client, GetParameters.Request(names=names), 'read MoveIt joint limits')
            if res is None or len(res.values) != len(names):
                return {}
            model = ElementTree.fromstring(res.values[0].string_value)
            try:
                from ur7e.kinematics import WristChain
                self.wrist_chain = WristChain(model, self.p['base_frame'], self.p['ik_link'], C.UR_JOINT_NAMES)
            except (ImportError, ValueError, AttributeError, RuntimeError) as error:
                self.log.warn(f'Using MoveIt FK services for all waypoints: {error}')
            limits = {}
            for i, joint in enumerate(C.UR_JOINT_NAMES):
                elem = model.find(f"joint[@name='{joint}']/limit")
                if elem is None:
                    return {}
                vmax = float(elem.attrib['velocity'])
                offset = 1 + i * len(fields)
                has_v, v, has_a, a = res.values[offset:offset + len(fields)]
                if has_v.bool_value:
                    vmax = min(vmax, v.double_value)
                if not (0 < vmax < math.inf and has_a.bool_value and 0 < a.double_value < math.inf):
                    return {}
                limits[joint] = (vmax, a.double_value)
            return limits
        except (ElementTree.ParseError, KeyError, ValueError) as error:
            self.log.warn(f'Could not read MoveIt joint limits: {error}')
            return {}
        finally:
            self.node.destroy_client(client)

    @staticmethod
    def _wait_done(future, timeout: float, guard=None):
        deadline = time.monotonic() + timeout
        while not future.done():
            if time.monotonic() > deadline or (guard is not None and not guard()):
                return False
            time.sleep(0.002)
        return True

    @staticmethod
    def _wait(future, timeout: float, guard=None):
        """Block until an rclpy future is done (another thread must be spinning)."""
        return future.result() if MoveItArm._wait_done(future, timeout, guard) else None

    def _wait_scaled(self, future, duration: float, max_wall: float = 300.0, guard=None):
        """Wait for a trajectory result. Time only counts at the current pendant speed
        (slider at 20 % -> 1 s of trajectory takes 5 s), and while paused (0 %) it
        doesn't count at all. Fails after 1.5x the trajectory time + 3 s of progress."""
        budget = 1.5 * duration + 3.0
        progress, t_prev, t_start = 0.0, time.monotonic(), time.monotonic()
        while not future.done():
            if not rclpy.ok():
                return None, 'ROS shutdown during trajectory'
            if guard is not None and not guard():
                return None, 'trajectory canceled by the motion guard'
            time.sleep(0.01)
            now = time.monotonic()
            scale = self.speed_scaling()
            scale = 1.0 if scale is None else scale
            progress += (now - t_prev) * scale
            t_prev = now
            if progress > budget or now - t_start > max_wall:
                return None, 'trajectory execution time budget exceeded'
        return future.result(), 'trajectory result unavailable'

    def _call(self, client, request, what: str, guard=None):
        if guard is not None and not guard():
            return None
        ready = client.service_is_ready() if guard is not None else client.wait_for_service(
            timeout_sec=self.p['service_timeout'])
        if not ready:
            self.log.error(f'{what}: service {client.srv_name} not available (is MoveIt running?)')
            return None
        result = self._wait(client.call_async(request), self.p['service_timeout'], guard)
        if result is None and (guard is None or guard()):
            self.log.error(f'{what}: timed out')
        return result

    def wrist_pose(self, x: float, y: float, z: float,
                   quat=None, tool_length: Optional[float] = None) -> Pose:
        """Pose of ik_link that puts the tool tip at (x, y, z).

        Defaults: the paddle (``paddle_length``) pointing straight down. The pick
        routine passes the gripper's fingertip length and a yawed orientation.
        Assumes the tool hangs straight down from ik_link (true for down-facing poses).
        """
        length = self.p['paddle_length'] if tool_length is None else tool_length
        pose = Pose()
        pose.position.x = float(x)
        pose.position.y = float(y)
        pose.position.z = float(z) + length
        qx, qy, qz, qw = C.PADDLE_DOWN_QUAT_XYZW if quat is None else quat
        pose.orientation.x, pose.orientation.y = qx, qy
        pose.orientation.z, pose.orientation.w = qz, qw
        return pose

    # ================================================================ setup
    def wait_until_ready(self, timeout: float = 10.0) -> bool:
        """Wait for /joint_states and the trajectory action server."""
        deadline = time.monotonic() + timeout
        while self.joint_state() is None:
            if time.monotonic() > deadline:
                self.log.error('No /joint_states received (is ur_robot_driver running?)')
                return False
            time.sleep(0.05)
        if not self.traj_client.wait_for_server(timeout_sec=max(0.1, deadline - time.monotonic())):
            self.log.error(f'Action server {C.TRAJECTORY_ACTION} not available')
            return False
        return True

    def activate_trajectory_controller(self) -> bool:
        """Same as lab 5: make sure scaled_joint_trajectory_controller is the active one."""
        req = SwitchController.Request()
        req.activate_controllers = [C.TRAJECTORY_CONTROLLER]
        req.deactivate_controllers = list(C.OTHER_CONTROLLERS)
        req.strictness = SwitchController.Request.BEST_EFFORT
        req.activate_asap = True
        res = self._call(self.switch_client, req, 'switch_controller')
        ok = bool(res and res.ok)
        if not ok:
            self.log.warn('Could not confirm controller switch; continuing anyway')
        return ok

    def trajectory_controller_active(self) -> bool:
        result = self._call(self.controllers_client, ListControllers.Request(), 'list_controllers')
        return bool(result and any(c.name == C.TRAJECTORY_CONTROLLER and c.state == 'active'
                                   for c in result.controller))

    # ================================================================ planning
    def compute_ik(self, pose: Pose) -> Optional[JointState]:
        js = self.joint_state()
        req = GetPositionIK.Request()
        req.ik_request.group_name = self.p['planning_group']
        req.ik_request.ik_link_name = self.p['ik_link']
        req.ik_request.pose_stamped = PoseStamped(pose=pose)
        req.ik_request.pose_stamped.header.frame_id = self.p['base_frame']
        if js is not None:
            req.ik_request.robot_state.joint_state = js      # seed with current joints
        t = self.p['ik_timeout']
        req.ik_request.timeout = DurationMsg(sec=int(t), nanosec=int((t % 1) * 1e9))
        req.ik_request.avoid_collisions = True
        res = self._call(self.ik_client, req, 'compute_ik')
        if res is None or res.error_code.val != MoveItErrorCodes.SUCCESS:
            self.log.error(f'IK failed (code {getattr(getattr(res, "error_code", None), "val", None)})')
            return None
        return res.solution.joint_state

    def plan_to_joints(self, names: Sequence[str],
                       positions: Sequence[float]) -> Optional[JointTrajectory]:
        """Joint-space plan (lab 5 plan_to_joints). Only the UR arm joints are constrained."""
        req = GetMotionPlan.Request()
        mpr = req.motion_plan_request
        mpr.group_name = self.p['planning_group']
        mpr.allowed_planning_time = float(self.p['planning_time'])
        mpr.planner_id = self.p['planner_id']
        mpr.num_planning_attempts = 3
        mpr.max_velocity_scaling_factor = float(self.p['velocity_scaling'])
        mpr.max_acceleration_scaling_factor = float(self.p['acceleration_scaling'])
        goal = Constraints()
        for name, pos in zip(names, positions):
            if name in C.UR_JOINT_NAMES:
                goal.joint_constraints.append(JointConstraint(
                    joint_name=name, position=float(pos),
                    tolerance_above=0.01, tolerance_below=0.01, weight=1.0))
        mpr.goal_constraints.append(goal)
        res = self._call(self.plan_client, req, 'plan_kinematic_path')
        if res is None or res.motion_plan_response.error_code.val != MoveItErrorCodes.SUCCESS:
            self.log.error('Joint-space planning failed')
            return None
        return res.motion_plan_response.trajectory.joint_trajectory

    def plan_cartesian(self, pose: Pose, start=None, guard=None) -> Optional[JointTrajectory]:
        """Straight-line plan to ``pose`` (lab 3 straight_line).

        Starts from the current state, or from ``start`` = (joint_names, positions),
        e.g. the end of another trajectory that will run first.
        """
        req = GetCartesianPath.Request()
        req.header.frame_id = self.p['base_frame']
        req.header.stamp = self.node.get_clock().now().to_msg()
        if start is None:
            req.start_state.is_diff = True
        else:
            req.start_state.is_diff = False
            req.start_state.joint_state.name = list(start[0])
            req.start_state.joint_state.position = [float(v) for v in start[1]]
        req.group_name = self.p['planning_group']
        req.link_name = self.p['ik_link']
        req.waypoints = [pose]
        req.max_step = float(self.p['cartesian_max_step'])
        req.jump_threshold = 0.0
        req.avoid_collisions = True
        # Newer MoveIt versions accept speed scaling here; older ones ignore it.
        if hasattr(req, 'max_velocity_scaling_factor'):
            req.max_velocity_scaling_factor = float(self.p['velocity_scaling'])
            req.max_acceleration_scaling_factor = float(self.p['acceleration_scaling'])
        res = self._call(self.cart_client, req, 'compute_cartesian_path', guard)
        if res is None or res.error_code.val != MoveItErrorCodes.SUCCESS:
            self.log.error('Cartesian planning failed')
            return None
        traj = res.solution.joint_trajectory
        if not math.isfinite(res.fraction) or res.fraction < self.p['cartesian_min_fraction'] or not traj.points:
            self.log.error(f'Cartesian path only {res.fraction * 100:.0f}% complete')
            return None
        return traj

    def check_trajectory(self, traj: JointTrajectory,
                         tool_length: Optional[float] = None, quat=None,
                         max_rotation: float = None, samples=None, guard=None,
                         footprint=None, path_limits=None) -> Tuple[bool, str]:
        """FK every Nth point and make sure the paddle stays inside the safety box.

        Assumes the paddle hangs straight below ik_link (true for our down-facing
        orientation; approximate mid-motion for joint-space plans).
        With ``quat`` + ``max_rotation`` (rad): EVERY point is checked, and the tool's
        orientation may differ from ``quat`` by at most ``max_rotation`` anywhere.
        """
        if not valid_joint_trajectory(traj):
            return False, 'invalid joint positions or trajectory timestamps'
        stride = 1 if quat is not None or footprint is not None or self.check_descending_only \
            else max(1, int(self.p['fk_check_stride']))
        idx = list(range(0, len(traj.points), stride))
        if traj.points and idx[-1] != len(traj.points) - 1:
            idx.append(len(traj.points) - 1)
        length = self.p['paddle_length'] if tool_length is None else tool_length
        prev_z = None
        chain = self.wrist_chain if quat is not None and not self.check_descending_only else None
        if chain and set(traj.joint_names) != set(chain.names):
            chain = None
        indices = [traj.joint_names.index(name) for name in chain.names] if chain else []
        # Cross-check both ends against the current MoveIt model before trusting
        # any intermediate local FK. Fall back to the service on any mismatch.
        endpoints = {}
        def service_pose(i):
            req = GetPositionFK.Request()
            req.header.frame_id = self.p['base_frame']
            req.fk_link_names = [self.p['ik_link']]
            req.robot_state.joint_state.name = list(traj.joint_names)
            req.robot_state.joint_state.position = list(traj.points[i].positions)
            res = self._call(self.fk_client, req, 'compute_fk', guard)
            if res is None or res.error_code.val != MoveItErrorCodes.SUCCESS or not res.pose_stamped:
                return None
            pose = res.pose_stamped[0].pose
            p = pose.position
            orientation = ()
            if quat is not None:
                o = pose.orientation
                orientation = (o.x, o.y, o.z, o.w)
            return (p.x, p.y, p.z), orientation

        if chain:
            for i in dict.fromkeys((idx[0], idx[-1])):
                pose = service_pose(i)
                if pose is None:
                    return False, f'FK failed at point {i}'
                endpoints[i] = pose
                try:
                    xyz, orientation = chain.pose(traj.points[i].positions, indices)
                    matches = math.dist(xyz, pose[0]) <= 1e-6 and quat_angle(orientation, pose[1]) <= 1e-5
                except (ValueError, RuntimeError):
                    matches = False
                if not matches:
                    self.log.warn('Local wrist FK differs from MoveIt; using service validation')
                    self.wrist_chain = chain = None
                    break
        for i in idx:
            if guard is not None and not guard():
                return False, 'play path superseded during FK validation'
            pose = endpoints.get(i)
            if pose is None and chain:
                try:
                    pose = chain.pose(traj.points[i].positions, indices)
                except (ValueError, RuntimeError):
                    self.wrist_chain = chain = None
            if pose is None:
                pose = service_pose(i)
            if pose is None:
                return False, f'FK failed at point {i}'
            (x, y, z), orientation = pose
            point = (x, y, z - length)
            if self.check_descending_only:
                rising = prev_z is None or point[2] >= prev_z - 1e-4
                prev_z = point[2]
                if rising:
                    continue
            ok, reason = (self.limits if path_limits is None else path_limits).check(*point)
            if not ok or (footprint is not None and not footprint(point)):
                return False, f'trajectory point {i} unsafe: {reason if not ok else "paddle overlaps table boundary"}'
            if samples is not None:
                t = traj.points[i].time_from_start
                samples.append((t.sec + t.nanosec * 1e-9, point))
            if quat is not None:
                if not math.isclose(math.hypot(*orientation), 1.0, abs_tol=1e-3):
                    return False, f'invalid FK orientation at point {i}'
                ang = quat_angle(orientation, tuple(quat))
                if ang > max_rotation:
                    return False, (f'tool would rotate {math.degrees(ang):.2f} deg at trajectory '
                                   f'point {i} (max {math.degrees(max_rotation):.2f})')
        return True, 'ok'

    # ================================================================ execution
    @staticmethod
    def _terminal(future):
        if future is None:
            return True
        if not future.done() or future.cancelled() or future.exception() is not None:
            return False
        result = future.result()
        return result is not None and result.status in TERMINAL_STATUSES

    def pending_action_reason(self):
        if self._unresolved_goal is not None:
            return 'waiting for the previous trajectory goal acknowledgement'
        pending = self._unresolved_action
        if pending is not None:
            handle, future = pending
            if handle.status not in TERMINAL_STATUSES and not self._terminal(future):
                return 'waiting for a terminal result for the previous trajectory'
        return ''

    def _send_goal(self, goal):
        if self._play_cancel_client is None:
            return self.traj_client.send_goal_async(goal)
        # Keep the exact UUID even if the driver's acknowledgement is lost.
        self._submitted_id = UUID(uuid=list(uuid.uuid4().bytes))
        return self.traj_client.send_goal_async(goal, goal_uuid=self._submitted_id)

    def pending_goal_id(self):
        return bytes(self._submitted_id.uuid).hex() if self._submitted_id is not None else 'unknown'

    def _holding_endpoint(self, traj, sent_ns, *, hold_only=False, max_velocity=0.05, state=None):
        """Has a fresh controller sample reached this position move's final stopped reference?"""
        state = self._controller_state if state is None else state
        if state is None:
            return False
        stamp = state.header.stamp.sec * 10**9 + state.header.stamp.nanosec
        end = traj.points[-1]
        duration = end.time_from_start.sec * 10**9 + end.time_from_start.nanosec
        now = self.node.get_clock().now().nanoseconds
        if stamp < sent_ns + duration or not 0 <= now - stamp <= 40_000_000:
            return False
        ref, actual = state.reference, state.feedback
        phase = ref.time_from_start.sec * 10**9 + ref.time_from_start.nanosec
        if phase != 0 and (hold_only or phase != duration):
            return False
        size = len(traj.joint_names)
        if (len(state.joint_names) != size or set(state.joint_names) != set(traj.joint_names)
                or len(end.velocities) != size or any(abs(v) > 1e-6 for v in end.velocities)
                or any(len(a) != size for a in (ref.positions, ref.velocities, actual.positions, actual.velocities))):
            return False
        for name, target in zip(traj.joint_names, end.positions):
            i = state.joint_names.index(name)
            if not (abs(ref.positions[i] - target) <= 1e-6 and abs(ref.velocities[i]) <= 1e-6
                    and abs(actual.positions[i] - target) <= 0.002 and abs(actual.velocities[i]) <= max_velocity):
                return False
        return True

    def program_running_normally(self):
        return self._program_running and self._safety_mode == SafetyMode.NORMAL

    def recover_play_action(self, feedback_ready):
        """Resolve one stuck play action. A replacement can only hold the verified endpoint."""
        def enabled():
            return (rclpy.ok() and self.program_running_normally()
                    and feedback_ready())

        # A delayed acknowledgement may still arrive (and be canceled by its callback).
        # Never replace a goal of unknown identity, or a trajectory with a moving endpoint.
        first_stamp = last_stamp = None
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline and rclpy.ok():
            if not self.pending_action_reason():
                return True, 'previous goal resolved'
            pending = self._unresolved_action
            state = self._controller_state
            if (self._unresolved_goal is None and pending and self._cancel_endpoint and enabled()
                    and pending[0].status == GoalStatus.STATUS_CANCELING and state is not None
                    and self._holding_endpoint(*self._cancel_endpoint, hold_only=True, max_velocity=0.015, state=state)):
                stamp = state.header.stamp.sec * 10**9 + state.header.stamp.nanosec
                if last_stamp is None or not 0 <= stamp - last_stamp <= 40_000_000:
                    first_stamp = stamp
                last_stamp = stamp
                if stamp - first_stamp >= 100_000_000:
                    break
            else:
                first_stamp = last_stamp = None
            time.sleep(0.005)
        else:
            if not self.pending_action_reason():
                return True, 'previous goal resolved'
            if self._unresolved_goal is not None:
                return False, 'previous goal acknowledgement still missing'
            if not enabled():
                return False, 'normal safety mode, running program or fresh arm feedback missing'
            if self._cancel_endpoint is None:
                return False, 'previous goal has no checked stopping endpoint'
            return False, 'could not verify CANCELING and a sustained stationary endpoint'

        trajectory, sent_ns = self._cancel_endpoint
        if set(trajectory.joint_names) != set(C.UR_JOINT_NAMES):
            return False, 'incomplete play trajectory joint set'
        size = len(trajectory.joint_names)
        point = JointTrajectoryPoint(positions=list(trajectory.points[-1].positions),
                                     velocities=[0.0] * size, accelerations=[0.0] * size,
                                     time_from_start=DurationMsg(nanosec=100_000_000))
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = JointTrajectory(joint_names=list(trajectory.joint_names), points=[point])
        if not self.pending_action_reason():
            return True, 'previous goal resolved'
        if time.monotonic() - self._last_replacement < 10.0:
            return False, 'second unresolved action within 10 seconds of a replacement hold'
        if not (self.traj_client.server_is_ready() and enabled() and
                self._holding_endpoint(trajectory, sent_ns, hold_only=True, max_velocity=0.015)):
            return False, 'driver or endpoint changed before hold confirmation'
        # A successful action on the same single-goal controller confirms it has
        # accepted a replacement and can finish goals. Never replay the old path.
        self.log.info('Stuck cancellation: requesting one hold at the verified endpoint')
        ack = self._send_goal(goal)
        self._unresolved_goal = ack
        handle = self._wait(ack, self.cancel_result_timeout)
        if handle is None:
            ack.add_done_callback(self._cancel_late_goal)
            return False, 'stationary hold acknowledgement timed out'
        self._unresolved_goal = None
        if not handle.accepted:
            return False, 'stationary hold rejected'
        self._goal_handle = handle
        result = self._wait(handle.get_result_async(), self.cancel_result_timeout, enabled)
        if (result is None or result.status != GoalStatus.STATUS_SUCCEEDED or
                result.result.error_code != FollowJointTrajectory.Result.SUCCESSFUL):
            return False, 'stationary hold did not finish successfully'
        self._goal_handle = None
        confirmed_ns = self.node.get_clock().now().nanoseconds
        deadline = time.monotonic() + 0.15
        while time.monotonic() < deadline and enabled():
            state = self._controller_state
            if state is not None and self._holding_endpoint(trajectory, sent_ns, hold_only=True,
                                                            max_velocity=0.015, state=state):
                if state.header.stamp.sec * 10**9 + state.header.stamp.nanosec >= confirmed_ns:
                    self._unresolved_action = self._cancel_endpoint = None
                    self._last_replacement = time.monotonic()
                    # Keep one detached result listener for a late terminal report.
                    # It cannot change the current goal or grow an unbounded backlog.
                    if self._superseded_result is not None and not self._superseded_result.done():
                        self._superseded_result.cancel()
                    old_id = bytes(pending[0].goal_id.uuid).hex()
                    def log_late(future):
                        if self._terminal(future):
                            self.log.info(f'Superseded goal {old_id} reported status {future.result().status}')
                    self._superseded_result = pending[1]
                    pending[1].add_done_callback(log_late)
                    return True, 'stationary replacement hold confirmed'
            time.sleep(0.005)
        return False, 'stopped feedback missing after the replacement hold'

    def execute(self, traj: JointTrajectory, guard=None, trace=None, *, stopped_play_move=False) -> bool:
        """Send a trajectory to scaled_joint_trajectory_controller and wait for it to finish."""
        if not valid_joint_trajectory(traj) or self.pending_action_reason():
            return False
        ready = self.traj_client.server_is_ready() if guard is not None else self.traj_client.wait_for_server(
            timeout_sec=self.p['service_timeout'])
        if not ready:
            self.log.error('Trajectory action server not available')
            return False
        if guard is not None and not guard():
            return False
        self._cancel_endpoint = self._unresolved_action = None
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = traj
        if trace:
            trace('action_dispatch')
        sent_ns = self.node.get_clock().now().nanoseconds
        future = self._send_goal(goal)
        try:
            handle = self._wait(future, self.p['service_timeout'], guard)
        except Exception:
            self._unresolved_goal = future
            self.log.error('Could not establish whether the trajectory goal was accepted')
            return False
        if handle is None:
            self._unresolved_goal = future
            self._cancel_endpoint = (traj, sent_ns) if stopped_play_move else None
            future.add_done_callback(lambda completed: self._cancel_late_goal(completed, trace))
            self.log.error('Trajectory goal acknowledgement timed out')
            return False
        if not handle.accepted:
            if trace:
                trace('action_rejected')
            self.log.error('Trajectory goal rejected')
            return False
        if trace:
            trace('action_accepted')
        self._goal_handle = handle
        last = traj.points[-1].time_from_start
        duration = last.sec + last.nanosec * 1e-9
        result_future = handle.get_result_async()
        try:
            result, stop_reason = self._wait_scaled(result_future, duration, guard=guard)
        except Exception:
            self.log.error('Lost trajectory result; requesting cancellation')
            result, stop_reason = None, 'trajectory result lost'
        if stopped_play_move and stop_reason == 'trajectory canceled by the motion guard' and not result_future.done():
            # Humble can clear its active goal before its action monitor publishes
            # success. Canceling in that interval can strand the UUID in CANCELING.
            settling_until = time.monotonic() + 0.04

            def still_holding():
                return rclpy.ok() and (self._holding_endpoint(traj, sent_ns) or
                        (time.monotonic() < settling_until and
                         self._holding_endpoint(traj, sent_ns, hold_only=True, max_velocity=0.10)))

            if still_holding():
                if trace:
                    trace('awaiting_endpoint_result')
                self._wait_done(result_future, 0.12, still_holding)
        if not self._terminal(result_future):
            self._unresolved_action = (handle, result_future)
            self._cancel_endpoint = (traj, sent_ns) if stopped_play_move else None
            if handle.status not in CANCEL_UNNECESSARY:
                handle.cancel_goal_async()
                if trace:
                    trace('cancel_requested')
            if not result_future.done():
                self._wait_done(result_future, self.cancel_result_timeout)
        if self._terminal(result_future):
            result = result_future.result()
            if trace:
                trace('action_terminal', status=result.status, error_code=result.result.error_code,
                      detail=result.result.error_string)
        self._goal_handle = None
        if result is None:
            self.log.warn(stop_reason)
            return False
        if result.status != GoalStatus.STATUS_SUCCEEDED:
            self.log.warn(f'Trajectory ended with action status {result.status}')
            return False
        code = result.result.error_code
        if code != FollowJointTrajectory.Result.SUCCESSFUL:
            self.log.error(f'Trajectory failed: code {code} {result.result.error_string}')
            return False
        return True

    def _cancel_late_goal(self, future, trace=None):
        if future.cancelled() or future.exception() is not None or future.result() is None:
            self.log.error('Late trajectory acknowledgement outcome unknown; play remains inhibited')
            return
        handle = future.result()
        if handle.accepted:
            result = handle.get_result_async()
            self._unresolved_action = (handle, result)
            if not self._terminal(result) and handle.status not in CANCEL_UNNECESSARY:
                handle.cancel_goal_async()
                if trace:
                    trace('cancel_requested')
            if trace:
                def report(future):
                    if self._terminal(future):
                        terminal = future.result()
                        trace('action_terminal', status=terminal.status, error_code=terminal.result.error_code,
                              detail=terminal.result.error_string)
                result.add_done_callback(report)
        self._unresolved_goal = None

    def cancel(self):
        """Stop the current trajectory (if any). Safe to call from any thread."""
        if self._unresolved_goal is not None and self._play_cancel_client is not None and rclpy.ok():
            request = CancelGoal.Request()
            request.goal_info.goal_id = self._submitted_id
            response = self._wait(self._play_cancel_client.call_async(request), self.cancel_result_timeout)
            if response is None or response.return_code != CancelGoal.Response.ERROR_NONE:
                self.log.error(f'Driver did not confirm cancellation of unacknowledged goal {self.pending_goal_id()}')
        handle = self._goal_handle
        if handle is None and self._unresolved_action is not None:
            handle = self._unresolved_action[0]
        if handle is not None and handle.status not in CANCEL_UNNECESSARY:
            handle.cancel_goal_async()

    # ================================================================ high level
    def plan_tool_to(self, x: float, y: float, z: float, quat=None,
                     tool_length: Optional[float] = None, cartesian: bool = True,
                     joint_fallback: Optional[bool] = None, start=None, guard=None):
        """Plan (don't run) a move of the tool tip to (x, y, z) in base_link.

        Rejects goals outside ``self.limits``. Returns (trajectory or None, message).
        ``start`` = (joint_names, positions) plans from there instead of the current
        state (Cartesian only, no joint-space fallback).
        """
        if start is not None:
            cartesian, joint_fallback = True, False
        ok, why = self.limits.check(x, y, z)
        if not ok:
            return None, f'goal rejected by safety limits: {why}'
        pose = self.wrist_pose(x, y, z, quat, tool_length)
        fallback = self.p['joint_fallback'] if joint_fallback is None else joint_fallback
        traj = self.plan_cartesian(pose, start, guard=guard) if cartesian else None
        if traj is None and (not cartesian or fallback):
            if cartesian:
                self.log.warn('Falling back to IK + joint-space plan')
            sol = self.compute_ik(pose)
            if sol is None:
                return None, 'no IK solution'
            traj = self.plan_to_joints(sol.name, sol.position)
        if traj is None:
            return None, 'planning failed'
        return traj, 'planned'

    def move_straight(self, x: float, y: float, z: float, quat,
                      tool_length: Optional[float] = None,
                      max_rotation: float = math.radians(1.0), guard=None) -> Tuple[bool, str]:
        """Straight-line move of the tool tip to (x, y, z) holding orientation ``quat`` the
        whole way: no joint-space fallback, every point FK-checked against the safety
        limits AND for rotation (> ``max_rotation`` rad anywhere = rejected)."""
        traj, msg = self.plan_tool_to(x, y, z, quat, tool_length, cartesian=True,
                                      joint_fallback=False)
        if traj is None:
            return False, msg
        ok, why = self.check_trajectory(traj, tool_length, quat=quat, max_rotation=max_rotation)
        if not ok:
            return False, f'plan rejected: {why}'
        if not self.execute(traj, guard=guard):
            return False, 'execution failed'
        return True, 'done'

    def move_paddle_to(self, x: float, y: float, z: float,
                       cartesian: bool = True) -> Tuple[bool, str]:
        """Move the paddle bottom to (x, y, z) in base_link. Rejects unsafe goals.

        Returns (success, message).
        """
        traj, msg = self.plan_tool_to(x, y, z, cartesian=cartesian)
        if traj is None:
            return False, msg
        return self.run_trajectory(traj)

    def move_to_joints(self, names: Sequence[str],
                       positions: Sequence[float],
                       tool_length: Optional[float] = None) -> Tuple[bool, str]:
        """Joint-space move (e.g. home pose). The path is still safety-checked."""
        traj = self.plan_to_joints(names, positions)
        if traj is None:
            return False, 'planning failed'
        return self.run_trajectory(traj, tool_length)

    def run_trajectory(self, traj: JointTrajectory,
                       tool_length: Optional[float] = None) -> Tuple[bool, str]:
        """FK-check the whole path against ``self.limits``, then execute it."""
        ok, why = self.check_trajectory(traj, tool_length)
        if not ok:
            return False, f'plan rejected by safety limits: {why}'
        if not self.execute(traj):
            return False, 'execution failed'
        return True, 'done'

    _check_and_execute = run_trajectory   # old name

    def current_wrist_pose(self) -> Optional[Pose]:
        """FK of ik_link at the current joint state (base_link)."""
        js = self.joint_state()
        if js is None:
            return None
        req = GetPositionFK.Request()
        req.header.frame_id = self.p['base_frame']
        req.fk_link_names = [self.p['ik_link']]
        req.robot_state.joint_state = js
        res = self._call(self.fk_client, req, 'compute_fk')
        if res is None or res.error_code.val != MoveItErrorCodes.SUCCESS or not res.pose_stamped:
            return None
        return res.pose_stamped[0].pose

    @staticmethod
    def concat(first: JointTrajectory, second: JointTrajectory) -> JointTrajectory:
        """One trajectory that runs ``first`` then ``second`` (which must start where
        ``first`` ends). Sent as a single goal: no pause for replanning in between."""
        if list(first.joint_names) != list(second.joint_names):
            raise ValueError('trajectories have different joint orders')
        out = JointTrajectory()
        out.header = first.header
        out.joint_names = list(first.joint_names)
        out.points = list(first.points)
        last = first.points[-1].time_from_start
        t0 = last.sec + last.nanosec * 1e-9
        for pt in second.points[1:]:              # its first point == first's last point
            t = t0 + pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9
            new = JointTrajectoryPoint(positions=list(pt.positions),
                                       velocities=list(pt.velocities),
                                       accelerations=list(pt.accelerations))
            new.time_from_start = DurationMsg(sec=int(t), nanosec=int((t % 1) * 1e9))
            out.points.append(new)
        return out

    @staticmethod
    def speed_up(traj: JointTrajectory, factor: float, max_joint_speed: float) -> float:
        """Run a trajectory up to ``factor`` times faster (same path), but no joint faster
        than ``max_joint_speed`` rad/s. Returns the factor actually used (>= 1)."""
        peak = max((abs(v) for pt in traj.points for v in pt.velocities), default=0.0)
        if peak > 0:
            factor = min(factor, max_joint_speed / peak)
        if factor <= 1.0 or not traj.points:
            return 1.0
        for pt in traj.points:
            t = (pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9) / factor
            pt.time_from_start = DurationMsg(sec=int(t), nanosec=int((t % 1) * 1e9))
            pt.velocities = [v * factor for v in pt.velocities]
            pt.accelerations = [a * factor * factor for a in pt.accelerations]
        return factor

    @staticmethod
    def slow_down(traj: JointTrajectory, min_duration: float) -> JointTrajectory:
        """Stretch a trajectory in time so it takes at least ``min_duration`` seconds.

        Velocities scale by 1/f and accelerations by 1/f^2, so the path is unchanged.
        """
        if not traj.points:
            return traj
        last = traj.points[-1].time_from_start
        dur = last.sec + last.nanosec * 1e-9
        if dur <= 0 or dur >= min_duration:
            return traj
        f = min_duration / dur
        for pt in traj.points:
            t = (pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9) * f
            pt.time_from_start = DurationMsg(sec=int(t), nanosec=int((t % 1) * 1e9))
            pt.velocities = [v / f for v in pt.velocities]
            pt.accelerations = [a / (f * f) for a in pt.accelerations]
        return traj

    @staticmethod
    def shutdown(executor):
        executor.shutdown()
        if rclpy.ok():
            rclpy.shutdown()
