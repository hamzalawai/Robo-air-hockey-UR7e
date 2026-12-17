from dataclasses import replace
import math

import pytest

from prediction.intercept import InterceptParams, InterceptPlanner, Mode, aim_strike
from prediction.puck_physics import State


PARAMS = InterceptParams(0.73152, 0.38735, 0.13716, -0.26, 0.016, 0.0275)
SHOT = dict(valid=True, will_cross=True, y=0.0, std=0.004, vx=-0.4, vy=0.0, remaining=0.8)


def test_block_and_lost_tracking_reset():
    planner = InterceptPlanner(PARAMS)
    assert not planner.update(**SHOT).committed
    assert not planner.update(**SHOT).committed
    target = planner.update(**SHOT)
    assert (target.mode, target.x, target.y, target.committed) == (Mode.BLOCK, -0.26, 0.0, True)
    assert planner.update(**(SHOT | {'valid': False})).mode == Mode.HOLD
    assert not planner.update(**SHOT).committed


def test_strike_aims_toward_goal_and_holds_intent_as_deadline_approaches():
    params = replace(PARAMS, strike_enabled=True)
    planner = InterceptPlanner(params)
    for _ in range(params.commit_window):
        target = planner.update(**SHOT)
    assert target.mode == Mode.STRIKE
    assert target.x == pytest.approx(params.line_x - params.puck_radius - params.paddle_radius)
    assert 0 < target.vx <= params.strike_max_speed and target.vy == 0
    assert planner.update(**(SHOT | {'remaining': 0.1})) == target
    assert planner.update(**(SHOT | {'remaining': -0.02})).mode == Mode.HOLD


def test_infeasible_strike_leaves_blocking_available():
    params = replace(PARAMS, strike_enabled=True, strike_max_speed=0.015)
    assert aim_strike(params, 0.0, -0.4, 0.0, 1.0) is None
    planner = InterceptPlanner(params)
    for _ in range(params.commit_window):
        target = planner.update(**SHOT)
    assert target.mode == Mode.BLOCK


def test_strike_uses_available_speed_to_preserve_goal_direction():
    params = replace(PARAMS, strike_enabled=True)
    aim = aim_strike(params, 0.0, -0.4, 0.0, 1.0, speed_scaling=0.2)
    assert aim is not None
    assert 0.018 <= aim.vx <= 0.04
    assert aim.vy == 0


def test_demo_block_follows_puck_across_the_table():
    from dataclasses import replace
    goalie = InterceptPlanner(PARAMS)
    wide = InterceptPlanner(replace(PARAMS, block_half_width=0.14, block_all_shots=True))
    shot = dict(valid=True, will_cross=True, std=0.002, vx=-0.5, vy=0.0, remaining=0.5)
    # aimed at the goal mouth's edge region: goalie clamps to +/-4.1 cm, demo follows
    assert goalie.update(y=0.06, **shot).y == pytest.approx(0.13716 / 2 - 0.0275)
    assert wide.update(y=0.06, **shot).y == pytest.approx(0.06)
    # wide of the goal: goalie goes HOME, demo still blocks (clamped to its reach)
    assert goalie.update(y=0.12, **shot).mode == Mode.HOME
    target = wide.update(y=0.17, **shot)
    assert target.mode == Mode.BLOCK and target.y == pytest.approx(0.14)
    with pytest.raises(ValueError):
        replace(PARAMS, block_half_width=0.2)


def test_preposition_shades_the_goal_center_then_uses_full_reach_for_a_shot():
    p = replace(PARAMS, block_half_width=.14, block_all_shots=True, preposition_half_width=.02)
    planner = InterceptPlanner(p)
    waiting = SHOT | {'will_cross': False}
    for px, py in ((.20, .05), (.10, -.17), (.04, .17)):
        target = planner.update(**waiting, resting_puck=(px, py))
        projected = py * (p.line_x + p.length / 2) / (px + p.length / 2)
        assert target.mode == Mode.HOME
        assert target.y == pytest.approx(max(-.02, min(.02, projected)))
        assert abs(target.y) < p.paddle_radius
    for resting in (None, (-.1, .1), (.2, float('nan')), (.2, .3)):
        assert planner.update(**waiting, resting_puck=resting).y == 0.
    assert planner.update(**(waiting | {'valid': False}), resting_puck=(.2, .1)).mode == Mode.HOLD
    incoming = planner.update(**(SHOT | {'y': .12}))
    assert incoming.mode == Mode.BLOCK and incoming.y == pytest.approx(.12)
    wider = InterceptPlanner(replace(p, preposition_gain=3., preposition_half_width=.06))
    for px, py in ((.2, .05), (.04, .17), (.04, -.17), (.2, 0.)):
        args = waiting | {'resting_puck': (px, py)}
        assert wider.update(**args).y == pytest.approx(3 * planner.update(**args).y)
    with pytest.raises(ValueError):
        replace(p, preposition_half_width=p.goal_width / 2 + .001)


def test_preposition_requires_a_current_sighting_and_low_total_speed():
    assert State(.2, .1, .02, -.02).resting_position(0., .05) == (.2, .1)
    assert State(.2, .1, .04, .04).resting_position(0., .05) is None
    assert State(.2, .1, 0., 0.).resting_position(.03, .05) is None


def test_measured_box_covers_both_axes_and_keeps_contact_clearance():
    from ur7e.play_box import PlayBox
    box = PlayBox(-.33, -.04, -.12, .14)
    planner = InterceptPlanner(replace(PARAMS, preposition_gain=4., preposition_half_width=.06,
                                       block_all_shots=True), box)
    for x, y in ((box.x_max, box.y_max), (box.x_min, box.y_min)):
        target = planner.update(**(SHOT | {'y': math.copysign(.18, y)}), crossing_x=x)
        assert (target.x, target.y) == pytest.approx((x, y))
    waiting = SHOT | {'will_cross': False}
    paddle = (-.30, -.09)
    puck = (-.07, .10)
    target = planner.update(**waiting, resting_puck=puck, paddle_xy=paddle)
    assert box.contains(target.x, target.y)
    assert target.x > paddle[0] and target.y > paddle[1]
    assert math.dist((target.x, target.y), puck) == pytest.approx(PARAMS.puck_radius + PARAMS.paddle_radius)
    again = planner.update(**waiting, resting_puck=puck, paddle_xy=(target.x, target.y))
    assert (again.x, again.y) == pytest.approx((target.x, target.y))
    staged = planner.update(**waiting, resting_puck=(.2, .16), paddle_xy=paddle)
    assert staged.x == PARAMS.line_x and 0 < staged.y <= PARAMS.paddle_radius + PARAMS.puck_radius - PARAMS.hysteresis
    assert planner.update(**(SHOT | {'valid': False}), paddle_xy=paddle).mode == Mode.HOLD


def test_box_block_shortens_lateral_travel_only_with_forecast_clearance():
    from ur7e.play_box import PlayBox
    box = PlayBox(-.33, -.04, -.14, .14)
    planner = InterceptPlanner(replace(PARAMS, block_all_shots=True), box)
    def block(y, std, remaining):
        planner.reset()
        return planner.update(**(SHOT | dict(y=y, std=std, remaining=remaining)),
                              paddle_xy=(PARAMS.line_x, 0.), speed_scaling=.75)
    for y in (-.10, .10):
        shortened = block(y, .003, .4)
        assert shortened.mode == Mode.BLOCK and box.contains(shortened.x, shortened.y)
        assert 0 < abs(shortened.y) < abs(y)
        assert abs(y - shortened.y) + PARAMS.hysteresis == pytest.approx(PARAMS.paddle_radius)
        moderate = block(y, .025, .4)
        assert abs(y - moderate.y) + .025 + PARAMS.hysteresis == pytest.approx(PARAMS.paddle_radius + PARAMS.puck_radius)
        assert block(y, .003, 2.).y == shortened.y
        assert block(y, .050, .4).y == y
    assert block(.18, .003, .4).y == box.y_max


def test_block_keeps_covered_target_but_commits_to_an_uncovered_revision():
    from ur7e.play_box import PlayBox
    planner = InterceptPlanner(PARAMS, PlayBox(-.33, -.04, -.14, .14))
    def observe(y, wrist_y):
        return planner.update(**(SHOT | dict(y=y)), paddle_xy=(PARAMS.line_x, wrist_y))
    first = observe(.06, 0.)
    assert observe(.056, .055).y == first.y
    assert observe(-.09, .055).y < -.06


def test_box_depth_scores_the_same_face_coverage_that_the_arm_will_use():
    from prediction.puck_physics import Table, choose_box_crossing
    from ur7e.play_box import PlayBox
    box = PlayBox(-.345, -.03, -.143, .143)
    state = State(.15, .10, -.35, 0.)
    paddle = (-.284, 0.)
    args = (state, Table(.786, .396, .020), box, paddle, .75, .005, -.284, .0275, 4.1, 2, .05, 2.5)
    covariance = [1e-6 if i % 5 == 0 else 0.0 for i in range(16)]
    crossing = choose_box_crossing(*args, covariance=covariance)
    assert crossing.path[-1][0] == pytest.approx(paddle[0])  # no unnecessary forward travel
    assert choose_box_crossing(*args).path[-1][0] != pytest.approx(paddle[0])


def test_nearest_covering_position_uses_both_axes_and_clips_to_box_edges():
    from prediction.puck_physics import covered_block_point
    from ur7e.play_box import PlayBox
    box = PlayBox(-.33, -.04, -.12, .14)
    def cover(center, paddle):
        return covered_block_point(*center, 0., paddle, box, .025, .020, .005)
    center = (-.2, .04)
    point = cover(center, (-.23, .00))
    assert point == pytest.approx((-.212, .024))
    assert cover(center, (-.205, .04)) == pytest.approx((-.205, .04))
    # The unconstrained projection is above the top edge. Intersect its chord.
    center = (-.2, .155)
    point = cover(center, (-.31, .14))
    assert point == pytest.approx((-.2 - math.sqrt(.02**2 - .015**2), .14))
    assert cover((-.2, .18), (-.31, .14)) == pytest.approx((-.2, .14))


def test_changing_intercept_depth_preserves_a_small_lateral_correction():
    from ur7e.play_box import PlayBox
    planner = InterceptPlanner(PARAMS, PlayBox(-.33, -.04, -.12, .14))
    first = planner.update(**(SHOT | {'y': .04}), crossing_x=-.20)
    second = planner.update(**(SHOT | {'y': .042}), crossing_x=-.24)
    assert (second.x, second.y) == pytest.approx((-.24, first.y))


def test_depth_selection_returns_matching_banked_crossing_and_deadline():
    from ur7e.play_box import PlayBox
    from prediction.puck_physics import Table, choose_box_crossing, predict_crossing
    box = PlayBox(-.345, -.03, -.143, .143)
    table = Table(.786, .396, .020)
    state = State(.15, .10, -.30, .20)
    def crossing_at(paddle):
        return choose_box_crossing(state, table, box, paddle, .75, .005, -.284, .0275,
                                   4.1, 2, .05, 2.5)
    for x in (box.x_min, -.19, box.x_max):
        expected = predict_crossing(state, x, table)
        actual = crossing_at((x, max(box.y_min, min(box.y_max, expected.y))))
        assert actual.path[-1] == pytest.approx(expected.path[-1])
        assert actual.elapsed == pytest.approx(expected.elapsed)
        assert actual.bounces == expected.bounces


def test_box_strike_falls_back_to_block_if_windup_would_leave_box():
    from ur7e.play_box import PlayBox
    box = PlayBox(-.33, -.04, -.12, .14)
    planner = InterceptPlanner(replace(PARAMS, strike_enabled=True), box)
    for _ in range(PARAMS.commit_window):
        target = planner.update(**SHOT, crossing_x=box.x_min + .005)
    assert target.mode == Mode.BLOCK and box.contains(target.x, target.y)
    for _ in range(PARAMS.commit_window):
        target = planner.update(**SHOT, crossing_x=-.2)
    assert target.mode == Mode.STRIKE
    assert box.contains(target.x - PARAMS.strike_travel, target.y)
    assert box.contains(target.x + PARAMS.strike_travel, target.y)
