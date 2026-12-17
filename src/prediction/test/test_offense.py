from dataclasses import replace
import math

import pytest

from ur7e.play_box import PlayBox

from prediction.intercept import InterceptParams, Mode
from prediction.offense import Opportunity, ReturnPlanner, contact_lines, profile, through_contact
from prediction.possession import DelayedOffensivePlay, OffensivePlay, clears_puck
from prediction.puck_physics import CheckedTravelTimes, State, Table, predict_crossing, propagate


P = InterceptParams(.786, .396, .13716, -.284, .020, .0275)
TABLE = Table(P.length, P.width, P.puck_radius, restitution=.85, drag=.1)
BOX = PlayBox(x_min=-.345, x_max=-.030, y_min=-.128, y_max=.128)
PLANES = (P.line_x, *contact_lines(P.line_x, P.puck_radius + P.paddle_radius, P.strike_travel))
ARGS = dict(valid=True, incoming=True, paddle=(P.line_x, 0.), scale=.75, arm_eta=0., table=TABLE)


def series(state):
    return [Opportunity(x, c.y, c.vx, c.vy, .002, round(c.elapsed * 1e9))
            for x in PLANES if (c := predict_crossing(state, x, TABLE))]


def commit(planner, observations, args=ARGS):
    first = planner.update(observations, now_ns=0, **args)
    assert first is None or first[0].preparing
    return planner.update(observations, now_ns=33_000_000, **args)


@pytest.mark.parametrize('state,side', [
    (State(.32, 0., -1.35, 0.), 0),
    (State(.32, .06, -.36, .015), None),
    (State(.32, -.00344, -.772, .456), 1),
    (State(.32, .00344, -.772, -.456), -1),
    (State(.32, .035, -.346, .478), -1),
])
def test_actual_disk_impulse_and_rail_flight_score_from_inside_station_box(state, side):
    planner = ReturnPlanner(P, box=BOX, move_speed=.5, corner_radius=.08)
    stroke, o = commit(planner, series(state))
    assert not stroke.preparing and not stroke.redirect
    if side is not None:
        assert stroke.bank == side
    speed = math.hypot(stroke.vx, stroke.vy)
    assert 0 < speed <= P.strike_max_speed * ARGS['scale'] + 1e-12
    fx, fy = stroke.vx / speed, stroke.vy / speed
    start = ARGS['paddle'] if stroke.from_paddle else (stroke.x - P.strike_travel*fx, stroke.y - P.strike_travel*fy)
    assert planner.inside(*start) and planner.inside(stroke.x + P.strike_travel*fx, stroke.y + P.strike_travel*fy)
    assert (stroke.x-start[0])*fy == pytest.approx((stroke.y-start[1])*fx, abs=1e-10)

    # Independently integrate from the modeled impact to the opponent's goal line.
    rx, ry = o.x - stroke.x, o.y - stroke.y
    gap = math.hypot(rx, ry)
    assert gap == pytest.approx(P.paddle_radius + P.puck_radius)
    nx, ny = rx/gap, ry/gap
    impulse = (1+P.impact_restitution) * ((stroke.vx-o.vx)*nx + (stroke.vy-o.vy)*ny)
    vx, vy = o.vx + impulse*nx, o.vy + impulse*ny
    coast = (P.length/2 - o.x) / vx
    elapsed = -math.log1p(-TABLE.drag * coast) / TABLE.drag
    end, bounces, _ = propagate(State(o.x, o.y, vx, vy), elapsed, TABLE)
    assert bounces == abs(stroke.bank)
    assert end.y == pytest.approx(stroke.aim_y)
    assert abs(end.y) + P.puck_radius + 2*o.std <= P.goal_width/2


def test_passive_redirect_can_use_a_fast_puck_when_arm_is_already_at_contact():
    planner = ReturnPlanner(P, box=BOX)
    x = P.line_x + P.paddle_radius + P.puck_radius
    obs = [Opportunity(x, 0., -1.35, 0., .002, 170_000_000)]
    stroke, _ = commit(planner, obs)
    assert stroke.redirect and not stroke.preparing
    assert (stroke.x, stroke.y) == pytest.approx(ARGS['paddle'])


def test_no_new_swing_on_uncertainty_busy_arm_expiry_or_out_of_bounds():
    obs = series(State(.32, 0., -.65, 0.))
    for modified, args in [
        ([replace(o, std=.06) for o in obs], ARGS),
        ([replace(o, deadline_ns=33_000_000) for o in obs], ARGS),
        ([replace(o, vx=.3) for o in obs], ARGS),
        ([replace(o, y=.25) for o in obs], ARGS),
        (obs, ARGS | {'scale': 0.}),
        (obs, ARGS | {'arm_eta': 2.5}),
        (obs, ARGS | {'paddle': (.04, .15)}),
        (obs, ARGS | {'valid': False}),
    ]:
        result = commit(ReturnPlanner(P, box=BOX), modified, args)
        assert result is None or (result[0].preparing and result[0].redirect)


def test_lock_uses_latest_deadline_and_hardware_veto_prevents_repeat_on_same_pass():
    planner = ReturnPlanner(P, box=BOX, move_speed=.5)
    obs = series(State(.32, 0., -.65, 0.))
    s, before = commit(planner, obs)
    revised = [replace(o, x=o.x+1e-15, deadline_ns=o.deadline_ns+3_000_000) for o in obs]
    same, fresh = planner.update(revised, now_ns=65_000_000, **ARGS)
    assert same is s and fresh.deadline_ns == before.deadline_ns+3_000_000
    planner.reject(fresh.deadline_ns)
    assert planner.update(obs, now_ns=90_000_000, **ARGS) is None
    assert planner.update([], now_ns=95_000_000, **(ARGS | {'valid': False})) is None
    assert planner.update(obs, now_ns=100_000_000, **ARGS) is None
    planner.update([], now_ns=150_000_000, **(ARGS | {'incoming': False}))
    assert commit(planner, obs)[0].preparing is False


def test_material_revision_releases_a_locked_stroke():
    obs = series(State(.32, 0., -.6, 0.))
    for change in ({'y': .08}, {'deadline_ns': 65_000_000}, {'std': .15}, {'vx': 1.}):
        planner = ReturnPlanner(P, box=BOX)
        assert not commit(planner, obs)[0].preparing
        assert planner.update([replace(o, **change) for o in obs], now_ns=68_000_000, **ARGS) is None
        assert planner.active is None


def test_stroke_time_accounts_for_acceleration_braking_and_uniform_retiming():
    assert profile(.01, .2, 1.) == pytest.approx((.2, .1, .005))
    assert through_contact(.005, .025, .2, 1.) == pytest.approx((.1, .1))
    assert through_contact(.025, .005, .2, 1.) == pytest.approx((2*math.sqrt(.03)-.1, .1))
    assert through_contact(.1, .05, .2, 1.) == pytest.approx((.6, .2))


def test_preparation_settles_after_a_single_noisy_revision_and_releases_at_contact():
    planner = ReturnPlanner(P, box=BOX)
    plane = P.line_x + P.paddle_radius + P.puck_radius + 0.16 * P.strike_travel
    o = Opportunity(plane, .03, -.5, 0., .04, 300_000_000)
    for t in (0, 33_000_000, 66_000_000):
        stage, at = planner.update([o], now_ns=t, **ARGS)
        assert stage.preparing and stage.redirect
    last, _ = planner.update([replace(o, y=.045)], now_ns=95_000_000, **ARGS)
    assert last.y == pytest.approx(stage.y)
    assert at.deadline_ns > o.deadline_ns
    assert planner.update([], now_ns=o.deadline_ns, **ARGS)[0] is last
    assert planner.update([], now_ns=at.deadline_ns + 1, **ARGS) is None


def test_forward_staging_moves_into_a_slow_incoming_puck_before_swing_confirmation():
    planner = ReturnPlanner(P, box=BOX, move_speed=.5)
    obs = [replace(o, std=.04) for o in series(State(.3, .01, -.3, 0.))]
    first, _ = planner.update(obs, now_ns=0, **ARGS)
    second, _ = planner.update(obs, now_ns=33_000_000, **ARGS)
    assert first.preparing and second.preparing and second.redirect
    assert second.x > first.x + .05
    assert planner.inside(second.x, second.y)
    assert planner.update(obs, now_ns=66_000_000, **(ARGS | {'valid': False})) is None


def test_late_forecast_for_the_same_live_approach_cannot_trigger_a_second_swing():
    planner = ReturnPlanner(P, box=BOX)
    obs = series(State(.32, 0., -.6, 0.))
    stroke, _ = commit(planner, obs)
    planner.reject(stroke.puck.deadline_ns)
    later = [replace(o, deadline_ns=o.deadline_ns + 2_000_000_000) for o in obs]
    for now in (1_600_000_000, 1_633_000_000):
        assert planner.update(later, now_ns=now, **ARGS) is None
    planner.update([], now_ns=1_890_000_000, **(ARGS | {'valid': False}))
    assert planner.update(later, now_ns=2_000_000_000, **ARGS)[0].preparing
    assert not planner.update(later, now_ns=2_033_000_000, **ARGS)[0].preparing


def test_staging_uses_checked_travel_from_the_measured_paddle():
    planner = ReturnPlanner(P, box=BOX, move_speed=.5)
    paddle = (P.line_x, 0.)
    target = (P.line_x+.08, 0.)
    vmax = .45
    accel = .81
    modeled = planner.positioning_time(paddle, target, vmax, accel)
    planner.travel_times = CheckedTravelTimes(paddle, [(*target, .8)])
    assert planner.positioning_time(paddle, target, vmax, accel) == pytest.approx(.8/.9)
    assert modeled < .8/.9
    moved = (paddle[0]+.018, paddle[1])
    assert planner.positioning_time(moved, target, vmax, accel) == pytest.approx(
        profile(math.dist(moved, target), vmax, accel)[0])


def observe_slow(play, state, paddle, frame, scale=.9):
    now = 1_000_000_000 + frame*33_000_000
    return play.update([], state=state, observed_ns=now, now_ns=now+8_000_000,
                       position_std=.002, paddle=paddle, scale=scale, arm_eta=0.,
                       table=TABLE, incoming=False)


@pytest.mark.parametrize('puck,paddle', [
    (State(-.14, .024, 0., 0.), (-.184, .024)),   # already touching
    (State(-.13, .015, -.045, .028), (-.29, .04)), # diagonal moving intercept
    (State(-.18, .01, .024, -.012), (-.17, .01)),  # puck behind the paddle
])
def test_powered_shot_scores_with_measured_goal_offset_and_keeps_its_deadline(puck, paddle):
    r = ReturnPlanner(P, box=BOX, move_speed=.5, corner_radius=.08)
    r.goal_y = -.022
    play = OffensivePlay(r)
    actions = []
    for frame in range(100):
        seen, _, _ = propagate(puck, frame*.033, TABLE)
        cmd = observe_slow(play, seen, paddle, frame)
        actions.append(cmd.action)
        assert r.inside(cmd.target.x, cmd.target.y)
        if cmd.action == 'swing':
            break
        endpoint = (cmd.target.x, cmd.target.y)
        assert clears_puck(paddle, endpoint, (seen.x, seen.y), play.clearance)
        distance = math.dist(paddle, endpoint)
        fraction = min(1., .22*.033/distance) if distance else 0.
        paddle = tuple(a+fraction*(b-a) for a, b in zip(paddle, endpoint))
    else:
        pytest.fail(f'No timed shot from {paddle} with actions {set(actions)}')

    s, deadline = cmd.stroke, cmd.deadline_ns
    expected, _, _ = propagate(puck, (deadline-1_000_000_000)*1e-9, TABLE)
    assert (s.puck.x, s.puck.y) == pytest.approx((expected.x, expected.y), abs=.003)
    speed = math.hypot(s.vx, s.vy)
    assert .04 < speed <= P.strike_max_speed*.9 + 1e-9
    assert r.inside(s.x + P.strike_travel*s.vx/speed, s.y + P.strike_travel*s.vy/speed)
    if puck.vx == puck.vy == 0.:
        assert 'windup' in actions
    gap = P.paddle_radius + P.puck_radius
    nx, ny = (s.puck.x-s.x)/gap, (s.puck.y-s.y)/gap
    impulse = (1+P.impact_restitution)*((s.vx-s.puck.vx)*nx + (s.vy-s.puck.vy)*ny)
    vx, vy = s.puck.vx+impulse*nx, s.puck.vy+impulse*ny
    assert impulse > 0 and vx > TABLE.drag*(r.goal_x-s.puck.x)
    coast = (r.goal_x-s.puck.x)/vx
    end, bounces, _ = propagate(State(s.puck.x, s.puck.y, vx, vy),
                                -math.log1p(-TABLE.drag*coast)/TABLE.drag, TABLE)
    assert bounces == abs(s.bank) and abs(end.y-r.goal_y) <= P.goal_width/2 - P.puck_radius
    assert speed > .65*P.strike_max_speed*.9
    # Every fresh observation up to impact must refresh the same stroke.
    for next_frame in range(frame+1, frame+100):
        if 1_008_000_000 + next_frame*33_000_000 >= deadline:
            break
        seen, _, _ = propagate(puck, next_frame*.033, TABLE)
        updated = observe_slow(play, seen, paddle, next_frame)
        assert updated.stroke is s and updated.deadline_ns == deadline


def test_pinned_puck_recovers_and_reacquisition_rearms():
    r = ReturnPlanner(P, box=BOX, move_speed=.5)
    play = OffensivePlay(r)
    paddle = (-.11, .12)
    for frame in range(24):
        pinned = State(-.13, TABLE.side_wall, 0., 0.)
        cmd = observe_slow(play, pinned, paddle, frame)
        assert cmd.action == 'recover'
        paddle = (cmd.target.x, cmd.target.y)
        assert r.inside(*paddle)
    assert paddle == r.home
    puck = State(-.14, .024, 0., 0.)
    for frame in range(24, 48):
        cmd = observe_slow(play, puck, paddle, frame)
        if cmd.action == 'swing':
            break
        paddle = cmd.target.x, cmd.target.y
    assert cmd.action == 'swing'
    play.reject(cmd.deadline_ns)
    assert play.drive is None
    # Track loss prevents any retry from the old contact. A parked, reacquired
    # puck gets a new deadline and an attainable speed after the hardware veto.
    assert observe_slow(play, None, paddle, 49).action == 'recover'
    for frame in range(50, 64):
        retry = observe_slow(play, puck, paddle, frame)
        if retry.action == 'swing':
            break
        paddle = retry.target.x, retry.target.y
    assert retry.action == 'swing' and retry.deadline_ns > cmd.deadline_ns
    assert 0 < math.hypot(retry.target.vx, retry.target.vy) < math.hypot(cmd.target.vx, cmd.target.vy)


@pytest.mark.parametrize('puck_y,bank', [(.025, False), (.127, True)])
def test_long_stroke_commits_before_the_positioning_move_starts(puck_y, bank):
    r = ReturnPlanner(P, box=BOX, move_speed=.5, corner_radius=.08)
    play = OffensivePlay(r)
    paddle = r.home
    stages = []
    for frame in range(100):
        jitter = .0007 if frame % 2 else -.0007
        s = State(-.065+jitter, puck_y-jitter, .02 if frame % 2 else -.02, 0.)
        cmd = observe_slow(play, s, paddle, frame)
        if cmd.action == 'swing':
            break
        assert cmd.action == 'windup'
        stage = cmd.target.x, cmd.target.y
        stages.append(stage)
        assert r.inside(*stage) and clears_puck(paddle, stage, (s.x,s.y), play.clearance)
        if frame >= 5:  # 165 ms dispatch delay, then 12 cm/s of measured progress
            dist = math.dist(paddle, stage)
            if dist:
                paddle = tuple(a + (b-a)*min(1., .12*.033/dist) for a,b in zip(paddle,stage))
    else:
        pytest.fail('Distant puck never produced a timed shot')
    assert math.dist(stages[0], r.home) > .10
    assert max(math.dist(stages[0], s) for s in stages) <= P.commit_tolerance
    stroke, o = cmd.stroke, cmd.stroke.puck
    assert bool(stroke.bank) == bank
    assert frame < 5 and cmd.target.mode == Mode.DRIVE
    assert math.dist(paddle, (stroke.x, stroke.y)) > .10
    assert math.hypot(stroke.vx, stroke.vy) == pytest.approx(P.strike_max_speed*.9)
    gap = P.puck_radius + P.paddle_radius
    nx, ny = (o.x-stroke.x)/gap, (o.y-stroke.y)/gap
    impulse = (1+P.impact_restitution)*((stroke.vx-o.vx)*nx + (stroke.vy-o.vy)*ny)
    outbound = State(o.x, o.y, o.vx+impulse*nx, o.vy+impulse*ny)
    coast = (r.goal_x-o.x)/outbound.vx
    end, bounces, _ = propagate(outbound, -math.log1p(-TABLE.drag*coast)/TABLE.drag, TABLE)
    assert bounces == abs(stroke.bank) and abs(end.y-r.goal_y) < P.goal_width/2-P.puck_radius

@pytest.mark.parametrize('paddle,puck', [
    ((-.215, .085), State(-.064, .065, 0., 0.)),
    ((-.316, -.097), State(-.145, -.068, -.055, .01)),
])
def test_commit_at_measured_off_center_pose_and_cancel_on_deflection(paddle, puck):
    play = OffensivePlay(ReturnPlanner(P, box=BOX, move_speed=.5))
    for frame in range(15):
        seen, _, _ = propagate(puck, frame*.033, TABLE)
        cmd = observe_slow(play, seen, paddle, frame)
        if cmd.action == 'swing':
            break
    assert cmd.action == 'swing' and cmd.stroke.from_paddle
    assert cmd.target.mode == (Mode.DRIVE if puck.vx == 0 else Mode.STRIKE)
    dx, dy = cmd.target.x-paddle[0], cmd.target.y-paddle[1]
    assert dx*cmd.target.vy - dy*cmd.target.vx == pytest.approx(0.)
    assert math.hypot(cmd.target.vx,cmd.target.vy) >= .8*P.strike_max_speed*.9
    new = observe_slow(play, State(seen.x, seen.y-.10, 0., 0.), paddle, frame+1)
    assert new.stroke is not cmd.stroke


def test_straight_shot_from_close_range_winds_up_and_rearms_after_completion():
    params = replace(P, strike_max_speed=.32, strike_lead=.16)
    play = OffensivePlay(ReturnPlanner(params, box=BOX, move_speed=.5, acceleration=1.6))
    puck = State(-.14, 0., 0., 0.)
    paddle = (-.198, 0.)
    for frame in range(4):
        setup = observe_slow(play, puck, paddle, frame)
        assert setup.action == 'windup' and setup.target.x < paddle[0]-.025
    paddle = setup.target.x, setup.target.y
    shot = observe_slow(play, puck, paddle, 4)
    assert shot.target.mode == Mode.DRIVE and shot.target.vx == pytest.approx(.288)
    play.sent(shot.deadline_ns)
    for frame in range(5, 40):  # An ongoing motion is never retried on a timer.
        assert observe_slow(play, puck, paddle, frame).deadline_ns == shot.deadline_ns
    finished = 1_000_000_000 + 40*33_000_000
    play.completed(shot.deadline_ns, finished)
    # The wrist is now ahead of the puck. Follow the recovery waypoints.
    paddle = shot.target.x+.05, shot.target.y  # Follow-through left the striker touching the puck.
    for frame in range(40, 71):
        setup = observe_slow(play, puck, paddle, frame)
        assert setup.action == 'windup'
        endpoint = setup.target.x, setup.target.y
        assert play.returns.inside(*endpoint) and clears_puck(paddle, endpoint, (puck.x, puck.y), play.clearance)
        paddle = endpoint
    retry = observe_slow(play, puck, paddle, 71)
    assert retry.target.mode == Mode.DRIVE and retry.deadline_ns > shot.deadline_ns
    assert retry.target.vx == pytest.approx(.288)


def test_offense_test_skips_a_brief_backswing_before_a_direct_shot():
    play = DelayedOffensivePlay(ReturnPlanner(P, box=BOX, move_speed=.5))
    paddle = play.returns.home
    puck = State(-.065, .025, 0., 0.)
    moves = [observe_slow(play, puck, paddle, frame) for frame in range(5)]
    assert [move.action for move in moves[:2]] == ['watch', 'watch']
    assert all(move.target.mode in (Mode.HOLD, Mode.DRIVE) for move in moves)
    assert moves[-1].target.mode == Mode.DRIVE


def test_offense_test_confirms_a_needed_backswing_again_after_tracking_loss():
    play = DelayedOffensivePlay(ReturnPlanner(P, box=BOX, move_speed=.5))
    paddle = (-.10, 0.)
    puck = State(-.21, .01, 0., 0.)
    for start in (0, 10):
        for frame in range(start, start + 5):
            assert observe_slow(play, puck, paddle, frame).target.mode == Mode.HOLD
        for frame in (start + 5, start + 6):
            move = observe_slow(play, puck, paddle, frame)
            assert move.action == 'windup'
            assert clears_puck(paddle, (move.target.x, move.target.y), (puck.x, puck.y), play.clearance)
        assert observe_slow(play, None, paddle, start + 7).action == 'recover'


def test_delayed_offense_waits_backs_up_then_observes_the_result():
    params = replace(P, strike_max_speed=.32, strike_lead=.16)
    play = DelayedOffensivePlay(ReturnPlanner(params, box=BOX, move_speed=.5, acceleration=1.6))
    paddle = (-.198, .018)
    puck = State(-.14, .018, 0., 0.)
    for frame in range(11):
        assert observe_slow(play, puck, paddle, frame).target.mode == Mode.HOLD
    setup = observe_slow(play, puck, paddle, 11).target
    assert setup.mode == Mode.HOME and setup.x < paddle[0]-.025
    for frame in range(12, 20):
        # Each observation still requests the same endpoint as the wrist backs up.
        paddle = (paddle[0]-.002, paddle[1])
        jitter = replace(puck, y=puck.y + (-1)**frame*.001)
        target = observe_slow(play, jitter, paddle, frame).target
        assert (target.x, target.y) == (setup.x, setup.y)
    shot = observe_slow(play, puck, (setup.x, setup.y), 20)
    assert shot.target.mode == Mode.DRIVE and shot.target.vx > .28
    play.sent(shot.deadline_ns)
    play.completed(shot.deadline_ns, 1_660_000_000)
    for frame in range(21, 51):
        assert observe_slow(play, puck, paddle, frame).target.mode == Mode.HOLD
    assert observe_slow(play, puck, paddle, 51).action == 'windup'
    retry = observe_slow(play, puck, play.stage, 52)
    assert retry.target.mode == Mode.DRIVE and retry.deadline_ns != shot.deadline_ns


def test_delayed_offense_releases_close_puck_on_loss_or_a_new_fast_pass():
    play = DelayedOffensivePlay(ReturnPlanner(P, box=BOX, move_speed=.5))
    paddle = (-.198, 0.)
    puck = State(-.14, 0., 0., 0.)
    assert observe_slow(play, puck, paddle, 0).action == 'watch'
    assert observe_slow(play, None, paddle, 1).action == 'recover'
    assert observe_slow(play, puck, paddle, 2).action == 'watch'
    play.retry_at_ns = 4_000_000_000
    assert play.update([], state=State(-.09, .09, -.85, 0.), observed_ns=1_500_000_000,
                       now_ns=1_500_000_000, position_std=.002, paddle=paddle, scale=.9,
                       arm_eta=0., table=TABLE, incoming=True) is None
    assert play.close_since_ns is None and play.stage is None


def test_both_goal_corner_cuts_apply_to_attack_and_defensive_coverage():
    from prediction.puck_physics import covered_block_point

    box = replace(BOX, goal_corner_cut=.050)
    offense = ReturnPlanner(P, box=box)
    for y in (box.y_min, box.y_max):
        assert not offense.inside(box.x_min, y)
        target = covered_block_point(box.x_min, y, .005, offense.home, box,
                                     P.paddle_radius, P.puck_radius, P.hysteresis)
        assert box.contains(*target) and offense.inside(*target)
