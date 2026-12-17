import math

import numpy as np
import pytest

from prediction.puck_physics import State, Table, crossing_uncertainty, predict_crossing, propagate


def test_direct_shot_preserves_time_origin_and_path():
    table = Table(0.8, 0.4, 0.02)
    state = State(0.1, -0.02, -0.5, 0.1)
    crossing = predict_crossing(state, -0.2, table)
    assert crossing.elapsed == pytest.approx(0.6)
    assert crossing.y == pytest.approx(0.04)
    assert crossing.bounces == 0
    assert crossing.path[-1] == pytest.approx((-0.2, 0.04))
    covariance = np.diag([4e-6, 9e-6, 0.0, 0.0])
    assert crossing_uncertainty(state, crossing, covariance) == pytest.approx((9.16e-6)**0.5)


def test_bank_shot_uses_puck_radius_and_loses_lateral_speed():
    state = State(0.2, 0.1, -0.4, 0.2)
    table = Table(0.8, 0.4, 0.02, restitution=0.75)
    crossing = predict_crossing(state, -0.2, table)
    assert crossing.bounces == 1
    assert crossing.path[1] == pytest.approx((0.04, 0.18))
    assert crossing.y == pytest.approx(0.09)
    assert crossing.vy == pytest.approx(-0.15)
    assert predict_crossing(state, -0.2, table, max_bounces=0) is None


def test_two_bounces_and_non_threats():
    table = Table(0.8, 0.4, 0.02)
    crossing = predict_crossing(State(0.2, 0.0, -0.4, -0.65), -0.2, table)
    assert crossing.bounces == 2
    assert crossing.y == pytest.approx(0.07)
    assert predict_crossing(State(0.0, 0.0, 0.4, 0.0), -0.2, table) is None
    assert predict_crossing(State(-0.22, 0.0, -0.4, 0.0), -0.2, table) is None
    assert predict_crossing(State(0.0, 0.0, -0.01, 0.0), -0.2, table) is None
    with pytest.raises(ValueError, match='measured puck radius'):
        Table(0.8, 0.4, 0.0)


def test_drag_splits_exactly_and_can_stop_short_of_the_line():
    table = Table(.8, .4, .02, restitution=.8, drag=1.)
    start = State(.23, .11, -.4, .33)
    mid, _, _ = propagate(start, .2, table)
    split, _, _ = propagate(mid, .5, table)
    full, _, _ = propagate(start, .7, table)
    assert tuple(vars(split).values()) == pytest.approx(tuple(vars(full).values()))
    assert predict_crossing(start, -.2, table) is None


def test_bank_uncertainty_includes_restitution_and_rejects_non_psd_covariance():
    table = Table(.8, .4, .02, restitution=.8, drag=.3)
    state = State(.2, .10, -.4, .2)
    crossing = predict_crossing(state, -.2, table)
    assert crossing.bounces == 1
    assert crossing_uncertainty(state, crossing, np.zeros((4, 4)), table, .1) > .005
    bad = np.eye(4)
    bad[0, 1] = bad[1, 0] = 2
    assert np.isinf(crossing_uncertainty(state, crossing, bad, table))


def test_precomputed_flight_matches_independent_stepper_for_diverse_shots():
    from prediction.puck_physics import ShotPath
    rng = np.random.default_rng(106)
    counts = set()
    for _ in range(500):
        table = Table(.786, .396, .02, rng.uniform(.6, 1.), rng.uniform(0., .75))
        state = State(rng.uniform(-.1, .38), rng.uniform(-.178, .178),
                      -rng.uniform(.045, 1.8), rng.uniform(-2., 2.))
        flight = ShotPath(state, table, 4, .05, 2.5)
        for depth in (-.04, -.14, -.284, -.345):
            expected = predict_crossing(state, depth, table, 4, .05, 2.5)
            actual = flight.crossing(depth)
            if expected is None:
                assert actual is None
            else:
                assert actual.bounces == expected.bounces
                counts.add(actual.bounces)
                assert (actual.y, actual.vx, actual.vy, actual.elapsed) == pytest.approx(
                    (expected.y, expected.vx, expected.vy, expected.elapsed))
                np.testing.assert_allclose(actual.path, expected.path, atol=1e-12)
    assert counts == {0, 1, 2, 3, 4}


def test_checked_times_follow_direction_and_driver_scaling_only_with_sample_support():
    from prediction.puck_physics import CheckedTravelTimes
    origin = (-.25, 0.)
    times = CheckedTravelTimes(origin, [(-.25, .0625, 1.), (-.1875, 0., .5)])
    assert times.estimate(origin, (-.25, .04), .8) == pytest.approx(1.025)
    assert times.estimate(origin, (-.21, 0.), .8) == pytest.approx(.525)
    assert times.estimate(origin, (-.25, .09), .8) is None
    assert times.estimate(origin, (-.25, -.04), .8) is None
    assert times.estimate((-.23, .0), (-.20, .0), .8) is None
    with pytest.raises(ValueError):
        CheckedTravelTimes(origin, [(-.20, 0., math.nan)])


def test_early_arrival_margin_uses_longitudinal_position_and_speed_uncertainty():
    from prediction.puck_physics import CrossingForecast
    state = State(.1, 0., -.5, .1)
    table = Table(.8, .4, .02)
    crossing = predict_crossing(state, -.2, table)
    forecast = CrossingForecast(state, table, np.diag([.01**2, 0., .05**2, 0.]))
    assert forecast.arrival_std(crossing) == pytest.approx(math.hypot(.01, .05*.6)/.5)
