"""Unit tests for safety.py (pure Python - run with `pytest src/ur7e/test`)."""

import pytest

from ur7e.safety import WorkspaceLimits, check_path, disk_inside_table, valid_joint_trajectory

L = WorkspaceLimits(x_min=-0.3, x_max=0.3, y_min=0.3, y_max=0.8, z_min=0.05)


def test_paddle_clearance_and_numerically_invalid_trajectory():
    from types import SimpleNamespace as Sample

    assert disk_inside_table(0.33, 0.0, .8, .4, .05)
    assert not disk_inside_table(0.36, 0.0, .8, .4, .05)
    assert not disk_inside_table(float('nan'), 0.0, .8, .4, .05)
    time = Sample(sec=0, nanosec=0)
    point = Sample(positions=[0.], velocities=[], accelerations=[], effort=[], time_from_start=time)
    trajectory = Sample(joint_names=['joint'], points=[point])
    assert valid_joint_trajectory(trajectory)
    trajectory.points.append(point)
    assert not valid_joint_trajectory(trajectory)
    trajectory.points.pop()
    point.positions[0] = float('nan')
    assert not valid_joint_trajectory(trajectory)


def test_inside_is_safe():
    assert L.is_safe(0.0, 0.5, 0.10)
    assert L.is_safe(-0.3, 0.3, 0.05)          # boundaries are allowed


@pytest.mark.parametrize('p', [(-0.31, 0.5, 0.1), (0.31, 0.5, 0.1),
                               (0.0, 0.29, 0.1), (0.0, 0.81, 0.1), (0.0, 0.5, 0.04)])
def test_outside_is_rejected(p):
    ok, why = L.check(*p)
    assert not ok and why


def test_no_upper_z_limit():
    assert L.is_safe(0.0, 0.5, 5.0)


def test_clamp():
    assert L.clamp(0.0, 0.5, 0.1) == (0.0, 0.5, 0.1, False)
    assert L.clamp(1.0, 0.0, -1.0) == (0.3, 0.3, 0.05, True)


def test_check_path_reports_first_bad_point():
    ok, idx, _ = check_path(L, [(0, 0.5, 0.1), (0, 0.5, 0.0), (0, 0.9, 0.1)])
    assert not ok and idx == 1
    assert check_path(L, [(0, 0.5, 0.1)])[0]


def test_bad_limits_raise():
    with pytest.raises(ValueError):
        WorkspaceLimits(x_min=1.0, x_max=0.0)


def test_xy_free_above_only_checks_z_up_high():
    hi = WorkspaceLimits(x_min=-0.3, x_max=0.3, y_min=0.3, y_max=0.8, z_min=0.05, xy_free_above=0.25)
    assert hi.is_safe(0.0, 0.1, 0.30)          # y out of box, but high: ok
    assert not hi.is_safe(0.0, 0.1, 0.20)      # y out of box, low: rejected
    assert hi.is_safe(0.0, 0.5, 0.20)
    assert not L.is_safe(0.0, 0.1, 0.30)       # default: x/y checked at any height
