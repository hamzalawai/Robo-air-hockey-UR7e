"""Same-frame ROS window, fallback and watchdog behavior with a controlled clock."""
from collections import deque
from types import SimpleNamespace as NS

import pytest

pytest.importorskip('rclpy')
from rclpy.time import Time
from airhockey_msgs.msg import ArmStatus, CreaseDetection, PuckState, TableCalibration

from prediction.intercept import InterceptParams, InterceptPlanner, Mode
from prediction.intercept_planner_node import InterceptPlannerNode
from prediction.offense import ReturnPlanner, contact_lines
from prediction.possession import OffensivePlay
from prediction.puck_physics import Table
from prediction.trajectory_predictor_node import TrajectoryPredictor


@pytest.mark.parametrize('interrupt_swing', ['rejection', 'missed_detection', 'completion'])
def test_predictor_window_to_controller_target_and_loss_without_hardware(interrupt_swing):
    p = InterceptParams(.786, .396, .13716, -.284, .020, .0275)
    table = Table(p.length, p.width, p.puck_radius)
    def clock():
        return NS(now=lambda: Time(nanoseconds=now))
    now = 1_000_000_000
    get_param = lambda _: NS(value=False)
    sent, windows = [], []
    arm = ArmStatus(state=ArmStatus.STATE_IDLE, paddle_x=p.line_x, paddle_y=0., speed_scaling=.75)
    arm.header.frame_id = 'table'
    planner = NS(travel_times=None, planner=InterceptPlanner(p), offense=OffensivePlay(ReturnPlanner(p, move_speed=.5)),
                 arm_status=arm, require_arm=True, arm_status_age=.35, last_frame_ns=None,
                 extra_latency=0., pucks={}, windows={},
                 target=None, pending_position=None, max_age=.20, future_tolerance=.03,
                 publisher=NS(publish=sent.append), get_parameter=get_param, get_clock=clock)
    for name in ('arm_ready', 'publish', 'on_puck', 'match_frame', 'on_window', 'on_crossing',
                 'offensive_return', 'confirm_position'):
        setattr(planner, name, getattr(InterceptPlannerNode, name).__get__(planner))
    predictor = NS(p=dict(defense_line_x=p.line_x, max_bounces=2, min_speed=.05, horizon=2.5,
                          max_capture_age=.2, future_tolerance=.03, max_detection_gap=.1,
                          extra_latency=0., wall_restitution_std=0.),
                   box=None, table=table, get_clock=clock, last_stamp_ns=None, get_parameter=get_param,
                   contact_lines=contact_lines(p.line_x, p.puck_radius+p.paddle_radius, p.strike_travel),
                   publisher=NS(publish=lambda msg: None), window_pub=NS(publish=windows.append, get_subscription_count=lambda: 1))
    predictor.crossing_message = TrajectoryPredictor.crossing_message.__get__(predictor)
    def observe(index, tracking=True, fresh_arm=True, unseen=0., parked=False):
        nonlocal now
        now = 1_000_000_000 + 33_000_000 * index
        if fresh_arm:
            arm.header.stamp = Time(nanoseconds=now).to_msg()
        puck = PuckState(x=.32 - index*.033*.7, y=0., vx=-.7, vy=0.)
        if parked:
            puck.x, puck.y, puck.vx = -.06, .03, 0.
        puck.header.stamp = Time(nanoseconds=now).to_msg()
        puck.header.frame_id = 'table'
        puck.status = puck.STATUS_TRACKING if tracking else puck.STATUS_LOST
        puck.time_since_detection = unseen
        TrajectoryPredictor.on_state(predictor, puck)
        if index % 2:
            planner.on_puck(puck)
        planner.on_window(windows[-1])
        if not index % 2:
            planner.on_puck(puck)
        return sent[-1]

    assert observe(0).mode == Mode.BLOCK
    strike = observe(1)
    assert strike.mode == Mode.STRIKE and strike.committed
    assert strike.header.stamp == windows[-1].defense.header.stamp
    assert any(strike.deadline == c.t_cross for c in windows[-1].contacts)
    assert strike.deadline != windows[-1].defense.t_cross
    count = len(sent)
    planner.on_window(windows[-1])
    assert len(sent) == count  # Duplicate capture must not extend the command.
    if interrupt_swing == 'missed_detection':
        assert observe(2, unseen=.033).mode == Mode.HOLD
    elif interrupt_swing == 'completion':
        InterceptPlannerNode.on_completed(planner, strike.deadline)
        assert observe(2).mode == Mode.BLOCK
        assert observe(3, parked=True).mode == Mode.BLOCK  # one frame to confirm crossing has gone
        for index in range(4, 32):
            assert observe(index, parked=True).mode == Mode.HOME
            if index == 14:
                InterceptPlannerNode.on_completed(planner, strike.deadline)  # duplicate result
        retry = observe(32, parked=True)
        assert retry.mode == Mode.DRIVE and retry.deadline != strike.deadline
        return
    else:
        InterceptPlannerNode.on_rejected(planner, strike.deadline)
    block = observe(3)
    assert block.mode == Mode.BLOCK
    assert observe(4, unseen=.033) is block  # accepted position keeps its original expiry
    lost = observe(5, unseen=.12)
    assert (lost.mode, lost.x, lost.y) == (Mode.HOME, p.line_x, 0.)
    assert observe(16, fresh_arm=False).mode == Mode.HOLD
    assert observe(17).mode == Mode.BLOCK
    now += 210_000_000
    arm.header.stamp = Time(nanoseconds=now).to_msg()
    InterceptPlannerNode.check_expiry(planner)
    assert (sent[-1].mode, sent[-1].x, sent[-1].deadline.sec) == (Mode.HOME, p.line_x, 0)
    now += 360_000_000
    InterceptPlannerNode.check_expiry(planner)
    assert sent[-1].mode == Mode.HOLD

    approach = observe(42, parked=True)
    assert approach.mode == Mode.HOME and approach.x > arm.paddle_x + .10
    assert observe(44, parked=True, unseen=.066) is approach
    assert observe(47, parked=True, unseen=.165) is approach
    assert not windows[-1].defense.tracking_valid  # the crossing forecast already expired
    recovered = observe(49, parked=True, unseen=.231)
    assert (recovered.mode, recovered.x, recovered.y) == (Mode.HOME, p.line_x, 0.)
    for index in range(50, 56):
        drive = observe(index, parked=True)
    assert drive.mode == Mode.DRIVE and drive.committed
    arm.state = ArmStatus.STATE_MOVING
    arm.target_x, arm.target_y = drive.x, drive.y
    assert observe(56, parked=True, unseen=.033) is drive
    assert observe(58, parked=True, unseen=.099).mode == Mode.HOLD


def test_pickup_geometry_to_goal_and_home(tmp_path):
    from ur7e import grip_store
    from ur7e.play_box import PlayBox
    from ur7e.play_box_markers import PlayBoxMarkers

    p = InterceptParams(.786, .396, .13716, -.284, .020, .0275)
    r = ReturnPlanner(p)
    planner = NS(return_planner=OffensivePlay(r))
    cal = TableCalibration(valid=True, marker_ids=[0, 1, -1, -1], table_length=.802)
    InterceptPlannerNode.on_calibration(planner, cal)
    assert r.goal_x == pytest.approx(.401)
    cal.valid, cal.table_length = False, .65
    InterceptPlannerNode.on_calibration(planner, cal)
    assert r.goal_x == pytest.approx(.401)

    path = str(tmp_path / 'grip.yaml')
    grip = dict(play_wrist_z=.05, place_x=.2, place_y=.7)
    params = {'play_height_file': path, 'play_height_max_age_h': 6., 'paddle_length': .15,
              'boundary.striker_radius': .0275}
    geometry = []
    markers = NS(box=PlayBox(-.345, -.03, -.128, .128), live_center=None, get_parameter=lambda k: NS(value=params[k]),
                 pub=NS(publish=lambda m: None), crease_pub=NS(publish=geometry.append),
                 get_clock=lambda: NS(now=lambda: Time(nanoseconds=1_000_000_000)))
    grip_store.save(dict(grip, crease_center_table=[-.36, .021, .001]), path)
    PlayBoxMarkers.publish(markers)
    InterceptPlannerNode.on_crease(planner, geometry[-1])
    assert r.home == (p.line_x, .021)
    assert next(r.lanes(NS(x=-.19, y=.04), p.goal_width/2-p.puck_radius,
                        Table(p.length, p.width, p.puck_radius)))[1] == .021
    geometry[-1].header.frame_id = 'base_link'
    geometry[-1].point.y = -.04
    InterceptPlannerNode.on_crease(planner, geometry[-1])
    assert r.goal_y == .021
    grip_store.save(grip, path)  # legacy or replacement grip without a measured center
    PlayBoxMarkers.publish(markers)
    InterceptPlannerNode.on_crease(planner, geometry[-1])
    assert r.goal_y == 0.

    markers.table_pose = ((.3, .7, -.12), (0., 0., 0., 1.))
    markers.crease_samples = deque(maxlen=5)
    markers.publish = lambda: PlayBoxMarkers.publish(markers)
    wrist = CreaseDetection(center_x=-.06, center_y=.685, surface_z=-.12, radius=.055, num_points=90)
    wrist.header.frame_id = 'base_link'
    for _ in range(5):
        PlayBoxMarkers.on_crease(markers, wrist)
    InterceptPlannerNode.on_crease(planner, geometry[-1])
    assert r.goal_y == pytest.approx(-.015)
