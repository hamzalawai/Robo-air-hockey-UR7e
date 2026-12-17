from types import SimpleNamespace

import pytest

from ur7e.motion_profile import joint_time_stretch


def point(sec, positions, velocities, accelerations):
    return SimpleNamespace(positions=positions, velocities=velocities, accelerations=accelerations,
                           time_from_start=SimpleNamespace(sec=sec, nanosec=0))


def test_velocity_limit_follows_joint_name_and_preserves_native_timing():
    traj = SimpleNamespace(joint_names=['b', 'a'], points=[
        point(0, [0, 0], [0, 1], [0, 0]), point(1, [0, 1], [0, 1], [0, 0])])
    limits = {'a': (2, 4), 'b': (0.1, 1)}
    assert joint_time_stretch(traj, limits, 0.25, 0.5) == pytest.approx(2)
    assert joint_time_stretch(traj, limits, 1, 1) == pytest.approx(1)


@pytest.mark.parametrize('accelerations,peak_v,peak_a', [([], 1.5, 6), ([0], 1.875, 10 / 3**0.5)])
def test_rest_to_rest_path_bounds_peaks_between_waypoints(accelerations, peak_v, peak_a):
    traj = SimpleNamespace(joint_names=['a'], points=[
        point(0, [0], [0], accelerations), point(1, [1], [0], accelerations)])
    # Even when every reported waypoint velocity/acceleration is zero, a moving
    # controller spline has interior extrema. Both independent caps must hold.
    assert joint_time_stretch(traj, {'a': (2, 100)}, 0.5, 1) >= peak_v
    assert joint_time_stretch(traj, {'a': (100, 2)}, 1, 0.5)**2 >= peak_a - 1e-12


def test_incomplete_model_or_derivatives_use_conservative_native_scaling():
    traj = SimpleNamespace(joint_names=['a'], points=[
        point(0, [0], [], []), point(1, [1], [], [])])
    assert joint_time_stretch(traj, {}, 0.5, 0.1) == pytest.approx(10**0.5)
    assert joint_time_stretch(traj, {'a': (3, 5)}, 0.5, 1.0) == pytest.approx(2)
