"""Live play guards exercised without a robot."""

from dataclasses import replace
from concurrent.futures import Future
import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip('moveit_msgs')
from airhockey_msgs.msg import PaddleTarget
from geometry_msgs.msg import TransformStamped
from action_msgs.msg import GoalStatus
from ur7e.arm_controller_node import ArmControllerNode, PlayGoal
from ur7e.moveit_interface import MoveItArm


@pytest.mark.parametrize('case', ['placed', 'stale wrist', 'stale joints', 'moving', 'drifting', 'missing joint'])
def test_current_play_grip_uses_fresh_stationary_feedback(monkeypatch, case):
    from rclpy.time import Time
    from sensor_msgs.msg import JointState
    from ur7e import arm_controller_node
    from ur7e.constants import UR_JOINT_NAMES

    now = 1_000_000_000
    wrist = TransformStamped()
    wrist.transform.translation.z = .048
    wrist.transform.rotation.y = 1.
    wrist.transform.rotation.w = 0.
    joints = JointState(name=UR_JOINT_NAMES, velocity=[0.] * 6)
    if case == 'missing joint':
        joints.name = UR_JOINT_NAMES[:-1]
    if case == 'moving':
        joints.velocity[3] = .2

    def advance(seconds):
        nonlocal now
        now += round(seconds * 1e9)
        if case != 'stale wrist':
            wrist.header.stamp = Time(nanoseconds=now).to_msg()
        if case != 'stale joints':
            joints.header.stamp = Time(nanoseconds=now).to_msg()
        if case == 'drifting':
            wrist.transform.translation.z += .0002

    monkeypatch.setattr(arm_controller_node, 'time', SimpleNamespace(
        monotonic=lambda: now * 1e-9, sleep=advance, time=lambda: 42.))
    monkeypatch.setattr(arm_controller_node.rclpy, 'ok', lambda: True)
    arm = SimpleNamespace(joint_state=lambda: joints, p={'ik_link': 'wrist_3_link'})
    node = SimpleNamespace(base_frame='base_link', arm=arm, now_ns=lambda: now,
                           transform=lambda *_: wrist, p={'play_height_tolerance': .0005})
    if case == 'placed':
        assert ArmControllerNode.current_play_grip(node) == dict(play_wrist_z=.048, place_x=0., place_y=0.,
                                                                 wrist_quat_xyzw=(0., 1., 0., 0.), saved_unix=42.)
    else:
        with pytest.raises(RuntimeError, match='stationary wrist'):
            ArmControllerNode.current_play_grip(node)


def test_unconfirmed_cancel_inhibits_planning_until_the_action_terminates():
    arm = MoveItArm.__new__(MoveItArm)
    arm._unresolved_goal = None
    handle = SimpleNamespace(status=GoalStatus.STATUS_CANCELING)
    future = Future()
    arm._unresolved_action = (handle, future)
    assert not ArmControllerNode.motion_ready(SimpleNamespace(arm=arm))
    assert 'terminal result' in arm.pending_action_reason()
    future.set_result(SimpleNamespace(status=GoalStatus.STATUS_CANCELING))
    assert arm.pending_action_reason()
    handle.status = GoalStatus.STATUS_CANCELED
    assert not arm.pending_action_reason()
    handle.status = GoalStatus.STATUS_EXECUTING
    future = Future()
    arm._unresolved_action = (handle, future)
    future.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED))
    assert not arm.pending_action_reason()


@pytest.mark.parametrize('condition,expect_cancel', [
    ('stopped', False), ('moving', True), ('old sample', True),
    ('wrong position', True), ('lost feedback', True), ('different joints', True),
    ('through motion', True), ('earlier segment', True), ('motion resumes', True),
    ('result never arrives', True), ('settling at driver hold', False), ('moving past endpoint', True),
])
def test_guard_cancel_at_controller_completion(monkeypatch, condition, expect_cancel):
    from builtin_interfaces.msg import Duration
    from control_msgs.msg import JointTrajectoryControllerState
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    from rclpy.time import Time

    arm = MoveItArm.__new__(MoveItArm)
    clock = SimpleNamespace(ns=1_000_000_000)
    clock.now = lambda: Time(nanoseconds=clock.ns)
    arm.node = SimpleNamespace(get_clock=lambda: clock)
    arm.log = SimpleNamespace(warn=lambda *args: None)
    arm.p = {'service_timeout': .1}
    arm.cancel_result_timeout = .1
    arm._play_cancel_client = None
    arm._unresolved_goal = arm._unresolved_action = None
    result = Future()
    handle = SimpleNamespace(accepted=True, status=GoalStatus.STATUS_EXECUTING, get_result_async=lambda: result)
    def finish(status):
        handle.status = status
        result.set_result(SimpleNamespace(status=status, result=SimpleNamespace(error_code=0, error_string='')))
    canceled = []
    def cancel():
        canceled.append(True)
        finish(GoalStatus.STATUS_CANCELED)
    handle.cancel_goal_async = cancel
    ack = Future()
    ack.set_result(handle)
    arm.traj_client = SimpleNamespace(server_is_ready=lambda: True, send_goal_async=lambda g: ack)
    end = JointTrajectoryPoint(positions=[.3, .1], velocities=[0., 0.], time_from_start=Duration(nanosec=300_000_000))
    traj = JointTrajectory(joint_names=['a', 'b'], points=[end])
    state = JointTrajectoryControllerState(joint_names=['b', 'a'])
    state.reference.positions, state.feedback.positions = [.1, .3], [.101, .3]
    state.reference.velocities, state.feedback.velocities = [0., 0.], [.035, 0.]
    if condition == 'moving':
        state.reference.velocities[0] = .1
    if condition in ('settling at driver hold', 'moving past endpoint'):
        state.feedback.velocities[0] = .0785  # value at cancellation in the 03:27 recording
        if condition == 'moving past endpoint':
            state.reference.time_from_start = end.time_from_start
    if condition == 'wrong position':
        state.reference.positions[0] = .105
    if condition == 'different joints':
        state.joint_names = ['b', 'c']
    if condition == 'earlier segment':
        state.reference.time_from_start = Duration(nanosec=100_000_000)
    if condition == 'through motion':
        end.velocities[0] = .15
    arm._controller_state = None if condition == 'lost feedback' else state
    def guard_stop(*args, **kwargs):
        clock.ns += 420_000_000
        state.header.stamp = Time(nanoseconds=clock.ns - (50_000_000 if condition == 'old sample' else 7_000_000)).to_msg()
        return None, 'trajectory canceled by the motion guard'
    arm._wait_scaled = guard_stop
    def wait(future, timeout, guard=None):
        if future is result and guard is not None and guard() and condition != 'result never arrives':
            if condition == 'motion resumes':
                state.reference.velocities[0] = .1
                assert not guard()
            else:
                finish(GoalStatus.STATUS_SUCCEEDED)
        return future.result() if future.done() else None
    arm._wait_done = wait
    monkeypatch.setattr('ur7e.moveit_interface.rclpy.ok', lambda: True)
    ok = arm.execute(traj, guard=lambda: True, stopped_play_move=True)
    assert bool(canceled) == expect_cancel
    assert ok == (not expect_cancel)


def test_block_corrections_under_the_striker_can_finish_but_expiry_and_hold_cancel():
    now = 1_000_000_000
    goal = PlayGoal(PaddleTarget.MODE_BLOCK, (0., 0., 0.), now, now + 500_000_000)
    node = SimpleNamespace(_lock=threading.Lock(), _latest_received=time.monotonic(), _clear_reason='planner requested HOLD',
                           motion_ready=lambda: True, now_ns=lambda: now, table_to_base=lambda: True,
                           endpoint_on_approach=lambda *args: False,
                           p={'goal_deadband': 0.005, 'paddle_radius': 0.0275, 'play.target_max_age': 0.2})
    def matches(latest):
        node._latest = latest
        return ArmControllerNode.check_latest_goal(node, goal)[0] is not None

    assert matches(replace(goal, point=(0., 0.02, 0.)))
    assert not matches(replace(goal, point=(0., 0.03, 0.)))
    assert not matches(replace(goal, deadline_ns=now))
    assert not matches(replace(goal, stamp_ns=now - 250_000_000))
    assert not matches(replace(goal, mode=PaddleTarget.MODE_HOME))
    assert not matches(None)
    assert ArmControllerNode.check_latest_goal(node, goal)[1] == 'planner requested HOLD'

    goal = replace(goal, mode=PaddleTarget.MODE_HOME, deadline_ns=0)
    first_block = replace(goal, mode=PaddleTarget.MODE_BLOCK, deadline_ns=now + 500_000_000)
    assert matches(replace(first_block, point=(0., 0.02, 0.)))
    assert not matches(replace(first_block, point=(0., 0.03, 0.)))
    assert not matches(replace(first_block, deadline_ns=now))
    assert ArmControllerNode.check_latest_goal(node, goal)[1] == 'puck crossing deadline passed'


def test_checked_block_can_finish_on_the_way_to_a_farther_target():
    now = 1_000_000_000
    wrist = TransformStamped()
    wrist.header.stamp.sec = 1
    node = SimpleNamespace(_lock=threading.Lock(), _latest_received=time.monotonic(),
                           _clear_reason='', motion_ready=lambda: True, now_ns=lambda: now,
                           table_to_base=lambda: True, base_frame='base_link', arm=SimpleNamespace(p={'ik_link': 'wrist'}),
                           transform=lambda *args: wrist,
                           p={'goal_deadband': .005, 'paddle_radius': .0275, 'play.target_max_age': .2})
    node.endpoint_on_approach = ArmControllerNode.endpoint_on_approach.__get__(node)
    goal = PlayGoal(PaddleTarget.MODE_BLOCK, (0., .06, 0.), now, now + 500_000_000)

    def compatible(x, y):
        node._latest = replace(goal, point=(x, y, 0.))
        return ArmControllerNode.check_latest_goal(node, goal)[0] is not None

    assert compatible(0., .14)
    assert not compatible(0., -.12)   # reverse
    assert not compatible(0., .02)    # stop short
    assert not compatible(.1, .14)    # different path
    wrist.header.stamp.sec = 0
    assert not compatible(0., .14)    # no fresh pose to establish direction


def test_warming_at_home_plans_without_motion_and_yields_to_a_shot(monkeypatch):
    from rclpy.time import Time
    from ur7e.play_box import PlayBox
    now = Time(nanoseconds=2_000_000_000)
    wrist = TransformStamped()
    wrist.header.stamp = now.to_msg()
    wrist.transform.translation.x = -.25
    table = TransformStamped()
    goal = PlayGoal(PaddleTarget.MODE_HOME, (-.25, 0., .02), now.nanoseconds)
    plans, published = [], []
    node = SimpleNamespace(play_box=PlayBox(-.345, -.03, -.143, .143), _latest=goal,
                           _lock=threading.Lock(), _warm_origin=None, _warm_points=[], _warm_published=0.,
                           _warm_times=None, base_frame='base', offset=(0., 0.), play_z=.02,
                           now_ns=lambda: now.nanoseconds, get_clock=lambda: SimpleNamespace(now=lambda: now),
                           motion_ready=lambda: True, transform=lambda a,b: wrist if b=='wrist' else table,
                           table_to_base=lambda: table, transform_point=lambda p,t: p,
                           p={'goal_deadband': .005, 'play.target_max_age': .2},
                           travel_pub=SimpleNamespace(publish=published.append),
                           arm=SimpleNamespace(joint_state=lambda: SimpleNamespace(name=['a'],velocity=[0.]),
                                               p={'ik_link': 'wrist'}))
    def plan(point, rotation, guard, frame):
        assert guard() and frame is None
        plans.append(point)
        if len(plans) == 2:
            node._latest = replace(goal, mode=PaddleTarget.MODE_BLOCK)
            assert not guard()
            return None, [], 'interrupted'
        return object(), [(0., goal.point), (.45, point)], 'checked'
    node.checked_path = plan
    monkeypatch.setattr('ur7e.arm_controller_node.rclpy.ok', lambda: True)
    ArmControllerNode.warm_next_block(node, goal, .01)
    assert len(published) == 1 and list(published[0].duration) == [.45]
    ArmControllerNode.warm_next_block(node, goal, .01)
    ArmControllerNode.warm_next_block(node, goal, .01)
    assert len(plans) == 2 and len(published) == 1


def test_cached_motion_still_needs_a_current_collision_checked_path_and_fk():
    from collections import OrderedDict
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    from builtin_interfaces.msg import Duration
    events, validations = [], []
    endpoint = [0.1]
    def build(*args, **kwargs):
        return JointTrajectory(joint_names=['a'], points=[
            JointTrajectoryPoint(positions=[0.], velocities=[0.]),
            JointTrajectoryPoint(positions=endpoint, velocities=[0.], time_from_start=Duration(sec=1))]), 'ok'
    def validate(traj, *, samples, **kwargs):
        validations.append(traj)
        samples.extend([(0., (0., 0., .1)), (1., (.1, 0., .1))])
        return True, 'ok'
    arm = SimpleNamespace(plan_tool_to=build, check_trajectory=validate,
                          slow_down=MoveItArm.slow_down, p={'velocity_scaling': .5,'acceleration_scaling': .9})
    node = SimpleNamespace(table_geometry=(0., 0., 0.), arm=arm, play_quat=(0.,0.,0.,1.),
                           _prepared_profiles=OrderedDict(), joint_limits={'a': (2.,3.)},
                           p={'play.max_speed': .5}, emit_trace=lambda stage,*a,**k: events.append(stage))
    def checked(frame):
        return ArmControllerNode.checked_path(node, (.1,0.,.1), .01, lambda: True, frame)[0]
    assert checked(None) is not None and len(node._prepared_profiles)==1
    assert checked(1) is not None and events.count('prepared_profile_hit')==1
    endpoint[0] += 1e-7
    assert checked(2) is not None and events.count('prepared_profile_hit')==1
    arm.plan_tool_to=lambda *a,**k: (None, 'collision')
    assert checked(3) is None and len(validations)==3


@pytest.mark.parametrize('mode,side_error,stamp_sec,stages', [
    (PaddleTarget.MODE_STRIKE, 0., 1, 0), (PaddleTarget.MODE_STRIKE, .01, 1, 1),
    (PaddleTarget.MODE_STRIKE, 0., 0, 1), (PaddleTarget.MODE_DRIVE, 0., 1, 0)])
def test_in_line_stroke_skips_only_staging_and_always_checks_timing(monkeypatch, mode, side_error, stamp_sec, stages):
    from ur7e import arm_controller_node as module
    monkeypatch.setattr(module.rclpy, 'ok', lambda: True)
    now = 1_000_000_000
    on_ready = mode == PaddleTarget.MODE_DRIVE
    deadline = now + (2_500_000_000 if on_ready else 250_000_000)
    goal = PlayGoal(mode, (0., 0., .1), now, deadline, (1., 0.), .1)
    monkeypatch.setattr(module.time, 'sleep', lambda _: pytest.fail('unnecessary wait before dispatch'))
    wrist = TransformStamped()
    wrist.header.stamp.sec = stamp_sec
    wrist.transform.translation.x = -.025
    wrist.transform.translation.y = side_error
    wrist.transform.translation.z = .1
    samples = [(0., (-.025, 0., .1)), (.25, (0., 0., .1)), (.5, (.025, 0., .1))]
    moves, checked, dispatch = [], [], []
    def path(end, rotation, guard, stamp):
        assert guard()
        checked.append(end)
        return object(), samples, 'checked'
    def execute(traj, guard, trace):
        assert guard()
        dispatch.append(traj)
        return True
    node = SimpleNamespace(
        p={'strike_travel': .025, 'play.dispatch_lead': 0., 'play.strike_timing_tolerance': .04,
           'play_height_tolerance': .0005},
        arm=SimpleNamespace(p={'ik_link': 'wrist', 'paddle_length': 0.}, speed_scaling=lambda: 1.,
                            slow_down=lambda *a: None, execute=execute),
        base_frame='base', transform=lambda *a: wrist, now_ns=lambda: now, joint_limits={},
        latest_matching=lambda g: goal, motion_ready=lambda: True, emit_trace=lambda *a, **kw: None,
        action_trace=lambda *a: None, limits=SimpleNamespace(is_safe=lambda *a: True),
        checked_path=path, move_to=lambda start, *a: (moves.append(start) is None, 'staged'))
    assert ArmControllerNode.strike(node, goal, .01)[0]
    assert len(moves) == stages and checked == [(.025, 0., .1)] and len(dispatch) == 1
    samples[1] = (.25, (0., 0., .105))
    assert not ArmControllerNode.strike(node, goal, .01)[0]
    samples[1] = (.25, (0., .015, .1))
    assert not ArmControllerNode.strike(node, goal, .01)[0]
    assert len(dispatch) == 1
