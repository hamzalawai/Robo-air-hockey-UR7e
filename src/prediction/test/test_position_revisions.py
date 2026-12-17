from types import SimpleNamespace

import pytest

pytest.importorskip('airhockey_msgs.msg')
from airhockey_msgs.msg import GoalCrossing
from rclpy.time import Time

from prediction.intercept import InterceptParams, InterceptPlanner, Mode
from prediction.intercept_planner_node import InterceptPlannerNode


def test_camera_frame_revisions_at_the_planner_output():
    # Exercise the callback and watchdog using source stamps 33 ms apart.
    now = 1_000_000_000
    sent = []
    node = SimpleNamespace(
        planner=InterceptPlanner(InterceptParams(.786, .396, .137, -.284, .020, .0275,
                                                 block_half_width=.14, block_all_shots=True)),
        offense=None, target=None, pending_position=None, last_frame_ns=None, max_age=.2, future_tolerance=.03,
        get_clock=lambda: SimpleNamespace(now=lambda: Time(nanoseconds=now)),
        arm_ready=lambda t: (True, 0., .75), publisher=SimpleNamespace(publish=sent.append),
        get_parameter=lambda name: SimpleNamespace(value=False))
    node.publish = InterceptPlannerNode.publish.__get__(node)
    node.confirm_position = InterceptPlannerNode.confirm_position.__get__(node)

    def observe(y=None, valid=True, lead_ms=500):
        nonlocal now
        now += 33_000_000
        msg = GoalCrossing()
        msg.header.stamp = Time(nanoseconds=now).to_msg()
        msg.header.frame_id = 'table'
        msg.tracking_valid = valid
        if y is not None:
            msg.will_cross = True
            msg.y_cross, msg.vx_cross = y, -.6
            msg.t_cross = Time(nanoseconds=now + lead_ms * 1_000_000).to_msg()
        InterceptPlannerNode.on_crossing(node, msg)

    observe()
    observe(.08)
    block = sent[-1]
    assert block.mode == Mode.BLOCK and block.y == .08
    observe()  # one missing crossing
    assert sent[-1] is block
    observe(.08)
    block = sent[-1]
    observe(-.09)  # one large jump
    assert sent[-1] is block
    observe(.08)
    observe(-.09)
    observe(-.10)  # confirmed revision uses the newest measurement
    assert sent[-1].y == -.10
    observe()
    observe()
    assert sent[-1].mode == Mode.HOME
    observe(.10, lead_ms=45)
    block = sent[-1]
    observe()
    assert sent[-1] is block
    now += 15_000_000
    InterceptPlannerNode.check_expiry(node)
    assert sent[-1].mode == Mode.HOLD
    observe(.08)
    observe(valid=False)
    assert sent[-1].mode == Mode.HOLD
