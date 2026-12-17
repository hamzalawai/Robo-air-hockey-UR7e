from types import SimpleNamespace

import pytest

from ur7e.strike_motion import contact_timing, follow_through_distance, ramp_into_contact


def test_contact_interpolates_timed_waypoints():
    samples = [(0.0, (-0.025, 0, 1)), (0.1, (-0.01, 0, 1)),
               (0.2, (0.01, 0, 1)), (0.35, (0.025, 0, 1))]
    assert contact_timing(samples, (0, 0, 1), (1, 0)) == pytest.approx((0.15, 0.2, 0.2))


def test_strike_path_that_misses_the_puck_is_rejected():
    samples = [(0.0, (-0.025, 0, 1)), (0.15, (0.02, 0.012, 1))]
    assert contact_timing(samples, (0, 0, 1), (1, 0)) is None


def test_flat_approach_accelerates_to_contact_and_preserves_the_braking_profile():
    samples = [(t*.1, (t*.02, 0., 0.)) for t in range(7)]
    pts = [SimpleNamespace(velocities=[.2], accelerations=[0.],
                           time_from_start=SimpleNamespace(sec=0, nanosec=0)) for _ in samples]
    timed = ramp_into_contact(SimpleNamespace(points=pts), samples, .4)
    assert [xyz for _, xyz in timed] == [xyz for _, xyz in samples]
    speeds = [.02/(b[0]-a[0]) for a,b in zip(timed,timed[1:])]
    assert speeds[0] < speeds[1] < speeds[2] < speeds[3] < .2
    assert pts[2].accelerations[0] > 0
    assert pts[4].velocities == pytest.approx([.2])
    assert speeds[4:] == pytest.approx([.2, .2])


def test_longer_follow_through_only_when_there_is_room_to_brake():
    def distance(room):
        return follow_through_distance((0., 0.), (1., 0.), .12, .025, lambda x, y: x <= room)
    assert distance(.06) == pytest.approx(.05)
    assert distance(.03) == pytest.approx(.025)
