"""Exercise the cancellation watchdog without connecting to hardware."""

from concurrent.futures import Future
import math
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip('moveit_msgs')
from action_msgs.msg import GoalStatus
from action_msgs.srv import CancelGoal
from builtin_interfaces.msg import Duration
from control_msgs.msg import JointTrajectoryControllerState
from rclpy.time import Time
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from unique_identifier_msgs.msg import UUID
from ur_dashboard_msgs.msg import SafetyMode

from ur7e import constants, moveit_interface
from ur7e.arm_controller_node import ArmControllerNode, PlayGoal
from ur7e.moveit_interface import MoveItArm


@pytest.mark.parametrize('case, holds, rearmed', [
    ('confirmed', 1, True), ('late terminal', 0, True), ('missing ack', 0, False),
    ('frozen sample', 0, False), ('moving actual', 0, False), ('other endpoint', 0, False),
    ('protective stop', 0, False), ('program stopped', 0, False), ('lost joints', 0, False),
    ('through trajectory', 0, False), ('still executing', 0, False), ('second recovery', 0, False),
    ('hold rejected', 1, False), ('hold ack timeout', 1, False), ('hold result timeout', 1, False),
    ('hold aborted', 1, False), ('hold error code', 1, False), ('no post-result sample', 1, False),
])
def test_watchdog(monkeypatch, case, holds, rearmed):
    arm = MoveItArm.__new__(MoveItArm)
    arm._goal_handle = None
    joints = constants.UR_JOINT_NAMES
    positions = [i * .1 for i in range(len(joints))]
    zero = [0.] * len(joints)
    end = JointTrajectoryPoint(positions=positions, velocities=zero, time_from_start=Duration(sec=1))
    traj = JointTrajectory(joint_names=joints, points=[end])
    arm._cancel_endpoint = (traj, 0) if case != 'through trajectory' else None
    old_result = Future()
    old = SimpleNamespace(status=GoalStatus.STATUS_CANCELING, goal_id=SimpleNamespace(uuid=bytes(16)))
    if case == 'still executing':
        old.status = GoalStatus.STATUS_EXECUTING
    arm._unresolved_action = (old, old_result)
    arm._unresolved_goal = Future() if case == 'missing ack' else None
    arm._safety_mode = SafetyMode.PROTECTIVE_STOP if case == 'protective stop' else SafetyMode.NORMAL
    arm._program_running = case != 'program stopped'
    arm._last_replacement = 1. if case == 'second recovery' else -math.inf
    arm._play_cancel_client = arm._superseded_result = None
    arm.cancel_result_timeout = .2
    arm.log = SimpleNamespace(info=lambda msg: None)

    state = JointTrajectoryControllerState(joint_names=joints)
    state.reference.positions, state.feedback.positions = positions, positions
    state.reference.velocities, state.feedback.velocities = zero, zero
    if case == 'other endpoint':
        state.reference.positions[0] += .1
    if case == 'moving actual':
        state.feedback.velocities[0] = .1
    arm._controller_state = state
    now = 2_000_000_000
    state.header.stamp = Time(nanoseconds=now - 1_000_000).to_msg()
    clock = SimpleNamespace(now=lambda: Time(nanoseconds=now))
    arm.node = SimpleNamespace(get_clock=lambda: clock)
    sent = []

    def tick(seconds):
        nonlocal now
        now += round(seconds * 1e9)
        if case != 'frozen sample' and not (sent and case == 'no post-result sample'):
            state.header.stamp = Time(nanoseconds=now - 1_000_000).to_msg()
        if case == 'late terminal':
            old.status = GoalStatus.STATUS_CANCELED

    monkeypatch.setattr(moveit_interface, 'time', SimpleNamespace(monotonic=lambda: now * 1e-9, sleep=tick))
    monkeypatch.setattr(moveit_interface.rclpy, 'ok', lambda: True)

    def send(goal):
        sent.append(goal)
        ack, result = Future(), Future()
        if case != 'hold result timeout':
            status = GoalStatus.STATUS_ABORTED if case == 'hold aborted' else GoalStatus.STATUS_SUCCEEDED
            result.set_result(SimpleNamespace(status=status, result=SimpleNamespace(
                error_code=-4 if case == 'hold error code' else 0)))
        handle = SimpleNamespace(accepted=case != 'hold rejected', get_result_async=lambda: result)
        if case != 'hold ack timeout':
            ack.set_result(handle)
        return ack

    arm.traj_client = SimpleNamespace(server_is_ready=lambda: True, send_goal_async=send)
    ok, reason = arm.recover_play_action(lambda: case != 'lost joints')
    assert ok == rearmed, reason
    assert len(sent) == holds
    if sent:
        hold = sent[0].trajectory
        assert list(hold.joint_names) == joints and len(hold.points) == 1
        assert list(hold.points[0].positions) == positions
        assert list(hold.points[0].velocities) == zero
    assert bool(arm.pending_action_reason()) != rearmed
    if case == 'confirmed':
        assert old_result is arm._superseded_result
        old_result.set_result(SimpleNamespace(status=GoalStatus.STATUS_CANCELED))
        assert not arm.pending_action_reason()
    assert now < 3_000_000_000


@pytest.mark.parametrize('resolved', [True, False])
def test_queue_flush_requires_a_new_frame(resolved):
    node = SimpleNamespace(_lock=threading.Lock(), _wake=threading.Event(), _box_return=threading.Event(), _ready=True, _resume_after_ns=-1,
                           _prepared_profiles={'old': 1}, _last_go=(0., 0.), _last_strike_ns=10,
                           now_ns=lambda: 200, feedback_ready=lambda: True)
    log = []
    logger = SimpleNamespace(warn=log.append, info=log.append, error=log.append)
    node.get_logger = lambda: logger
    events = []
    node.emit_trace = lambda stage, frame, **kw: events.append((stage, frame, kw))
    node.set_goal = ArmControllerNode.set_goal.__get__(node)
    old = PlayGoal(1, (0., 0., 0.), 100)
    assert node.set_goal(old)

    def recover(feedback_ready):
        assert node._latest is None and not node._wake.is_set()
        assert not node._prepared_profiles
        assert not node.set_goal(old)
        return resolved, 'test terminal outcome'

    node.arm = SimpleNamespace(pending_goal_id=lambda: 'original', recover_play_action=recover)
    assert ArmControllerNode.recover_commands(node, 100, 'missing result') == resolved
    assert node._last_go is None and node._last_strike_ns is None
    assert not node.set_goal(old)
    assert not node.set_goal(None, stamp_ns=180)
    assert node.set_goal(PlayGoal(1, (0., .01, 0.), 201)) == resolved
    assert events[0][0] == 'play_recovery_started'
    assert events[-1][0] == ('play_recovery_completed' if resolved else 'play_recovery_failed')
    assert len(log) == 2


def test_shutdown_cancels_only_the_unacknowledged_goal(monkeypatch):
    arm = MoveItArm.__new__(MoveItArm)
    arm._submitted_id = UUID(uuid=list(range(16)))
    arm._unresolved_goal = Future()
    arm._unresolved_action = arm._goal_handle = None
    arm.cancel_result_timeout = .1
    request_ids = []
    def cancel(request):
        request_ids.append(bytes(request.goal_info.goal_id.uuid))
        response = Future()
        response.set_result(CancelGoal.Response(return_code=CancelGoal.Response.ERROR_NONE))
        return response
    arm._play_cancel_client = SimpleNamespace(call_async=cancel)
    monkeypatch.setattr(moveit_interface.rclpy, 'ok', lambda: True)
    arm.cancel()
    assert request_ids == [bytes(range(16))]
