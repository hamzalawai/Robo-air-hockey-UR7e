"""Exercise return priority and rail clearance without sending a trajectory to a robot."""

from types import SimpleNamespace
from unittest.mock import Mock
import threading

import pytest

pytest.importorskip('moveit_msgs')
from airhockey_msgs.msg import PaddleTarget
from ur7e.arm_controller_node import ArmControllerNode, BoxReturnPath, PlayGoal
from ur7e.safety import WorkspaceLimits


def path(start, end, boundary=None):
    return BoxReturnPath(start, end, 0., .0005, (0., 0.),
                         ((0., 0., 0.), (0., 0., 0., 1.)),
                         (.786, .396, .0275), .08, boundary)


def test_only_a_straight_level_inward_return():
    route = path((-.346, .05), (-.343, .05))
    assert route.check(-.346, .05, 0.)[0]
    assert route.check(-.344, .05, 0.)[0]
    assert route.check(-.343, .05, 0.)[0]
    for point in ((-.347,.05,0.), (-.345,.055,0.), (-.345,.05,-.001), (-.341,.05,0.)):
        assert not route.check(*point)[0]


@pytest.mark.parametrize('start', [(-.37,0.), (-.01,0.), (-.36,.163), (-.2,.18)])
def test_rail_corner_and_center_line_hold(start):
    assert not path(start, (-.2, 0.)).check(*start, 0.)[0]


def test_measured_boundary_still_applies():
    boundary = ((-.34,-.13),(-.03,-.13),(-.03,.13),(-.34,.13))
    assert not path((-.346,0.), (-.33,0.), boundary).check(-.346,0.,0.)[0]


@pytest.mark.parametrize('result', ['success', 'path refused', 'endpoint outside'])
@pytest.mark.parametrize('mode', [PaddleTarget.MODE_BLOCK, PaddleTarget.MODE_STRIKE, PaddleTarget.MODE_DRIVE])
def test_return_preempts_and_drops_targets(result, mode):
    arm = Mock(p={'paddle_length': .15})
    arm.pending_action_reason.return_value = ''
    arm.program_running_normally.return_value = True
    limits = WorkspaceLimits(-.345, -.03, -.128, .128, -.0005)
    start = (-.346, 0., 0.)
    inside = (-.343, 0., 0.)
    actual = [start]
    quat = (0.,1.,0.,0.)
    node = SimpleNamespace(arm=arm, limits=limits, _ready=True, play_box=True, play_z=0.,
                           _box_return=threading.Event(), _return_failed=False,
                           _lock=threading.Lock(), _wake=threading.Event(), _resume_after_ns=-1,
                           _prepared_profiles={'old':1}, play_quat=quat,
                           p={'play_height_tolerance': .0005}, get_logger=Mock,
                           feedback_ready=lambda: True, now_ns=lambda: 200, emit_trace=Mock())
    node.wrist_feedback = lambda: (actual[0],quat)
    node.current_play_grip = lambda: dict(place_x=actual[0][0], place_y=0., play_wrist_z=.15,
                                          wrist_quat_xyzw=quat)
    set_goal = ArmControllerNode.set_goal.__get__(node)
    old = PlayGoal(mode, inside, 100)
    assert set_goal(old)
    assert not ArmControllerNode.motion_ready(node)
    assert node._box_return.is_set()
    assert not set_goal(old)

    def correct(*args):
        assert node._latest is None and not set_goal(old)
        if result == 'path refused':
            raise ValueError('test clearance failure')
        if result == 'success':
            actual[0] = inside
    node.return_to_box = Mock(side_effect=correct)
    ArmControllerNode.handle_box_return(node, .02)
    if result != 'success':
        ArmControllerNode.handle_box_return(node, .02)
        assert not node._ready and not set_goal(old)
        assert node._box_return.is_set()
    else:
        assert node._ready and not node._box_return.is_set()
        assert not node._prepared_profiles and not set_goal(old)
        assert set_goal(PlayGoal(mode, inside, 201))
    node.return_to_box.assert_called_once()


def test_box_exit_stops_an_offensive_follow_through_after_contact(monkeypatch):
    from geometry_msgs.msg import TransformStamped
    from ur7e import arm_controller_node as controller
    monkeypatch.setattr(controller.rclpy, 'ok', lambda: True)
    now = 1_000_000_000
    goal = PlayGoal(PaddleTarget.MODE_STRIKE, (-.255, 0., .1), now, now + 250_000_000, (1., 0.), .1)
    wrist = TransformStamped()
    wrist.header.stamp.sec = 1
    actual = wrist.transform.translation
    actual.x, actual.z = -.28, .1
    samples = [(0., (-.28, 0., .1)), (.25, goal.point), (.5, (-.23, 0., .1))]
    node = SimpleNamespace(
        p={'strike_travel': .025, 'play.dispatch_lead': 0., 'play.strike_timing_tolerance': .04,
           'play_height_tolerance': .0005},
        arm=SimpleNamespace(p={'ik_link': 'wrist', 'paddle_length': 0.}, speed_scaling=lambda: 1.,
                            pending_action_reason=lambda: '', slow_down=Mock()),
        latest_matching=lambda _: goal if now < goal.deadline_ns else None,
        base_frame='base', transform=lambda *args: wrist, now_ns=lambda: now, joint_limits={},
        play_box=True, _box_return=threading.Event(), _ready=True, play_z=.1, feedback_ready=lambda: True,
        wrist_feedback=lambda: ((actual.x, actual.y, actual.z), None),
        limits=WorkspaceLimits(-.345, -.030, -.128, .128, 0.),
        checked_path=lambda *args: (object(), samples, 'checked'), emit_trace=Mock(), action_trace=Mock())
    node.motion_ready = ArmControllerNode.motion_ready.__get__(node)

    def execute(traj, guard, trace):
        nonlocal now
        assert guard()
        now = goal.deadline_ns + 1
        assert guard()
        actual.x = -.346
        return guard()

    node.arm.execute = execute
    assert not ArmControllerNode.strike(node, goal, .01)[0]
    assert node._box_return.is_set()


@pytest.mark.parametrize('separation,expect_finish', [(.012, True), (.025, False)])
def test_last_centimeters_of_checked_swing_use_wrist_feedback(monkeypatch, separation, expect_finish):
    from geometry_msgs.msg import TransformStamped
    from ur7e import arm_controller_node as controller
    monkeypatch.setattr(controller.rclpy, 'ok', lambda: True)
    now = 1_000_000_000
    goal = PlayGoal(PaddleTarget.MODE_STRIKE, (0., 0., .1), now, now+250_000_000, (1., 0.), .1)
    target = goal
    wrist = TransformStamped()
    wrist.header.stamp.sec = 1
    wrist.transform.translation.x, wrist.transform.translation.z = -.025, .1
    samples = [(0., (-.025, 0., .1)), (.25, goal.point), (.5, (.025, 0., .1))]
    def execute(traj, guard, trace):
        nonlocal now, target
        now = goal.deadline_ns-70_000_000
        assert guard()
        target = None  # The puck disappears behind the striker.
        return guard()
    node = SimpleNamespace(
        p={'strike_travel': .025, 'play.dispatch_lead': 0., 'play.strike_timing_tolerance': .04,
           'play_height_tolerance': .0005}, joint_limits={}, base_frame='base',
        arm=SimpleNamespace(p={'ik_link': 'wrist', 'paddle_length': 0.}, speed_scaling=lambda: 1.,
                            execute=execute, slow_down=Mock()),
        latest_matching=lambda _: target, transform=lambda *args: wrist, now_ns=lambda: now,
        wrist_feedback=lambda: ((-separation, 0., .1), None), motion_ready=lambda: True,
        limits=SimpleNamespace(is_safe=lambda *args: True),
        checked_path=lambda *args: (object(), samples, 'checked'), emit_trace=Mock(), action_trace=Mock())
    assert ArmControllerNode.strike(node, goal, .01)[0] == expect_finish


@pytest.mark.parametrize('sign', [-1, 1])
def test_automatic_return_refuses_to_start_inside_goal_corner_cut(sign):
    from dataclasses import replace
    from ur7e.play_box import PlayBox

    start = (-.345, sign*.11)
    route = replace(path(start, (-.312, sign*.10)),
                    play_box=PlayBox(-.345, -.030, -.128, .128, .050))
    assert not route.check(*start, 0.)[0]
    assert route.check(*route.end, 0.)[0]
