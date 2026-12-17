import math

import numpy as np
import pytest

from ur7e.pick_math import (average_detections, choose_grasp_yaw, pick_heights, quat_angle,
                            quat_rotate, side_margin, tool_down_quat, tool_offset_to_base,
                            wrist_xy_with_camera_over)
from ur7e.striker_detector import (DetectorParams, detect_striker, fit_square,
                                   rgb_to_hsv_opencv, unpack_realsense_rgb)

LOW_Z = -0.10          # lower (lab) table: the striker stands on this
AH_Z = LOW_Z + 0.066   # air hockey table surface (6.6 cm), sits on the lower table
TOTAL_H = 0.062        # blue top -> striker bottom
BLUE = (30, 60, 200)
WHITE = (230, 230, 230)
BLACK = (20, 20, 20)
DOWN = (0.0, 1.0, 0.0, 0.0)


def patch(cx, cy, z, w, h, yaw, color, step=0.003, rng=None):
    u, v = np.meshgrid(np.arange(-w / 2, w / 2, step), np.arange(-h / 2, h / 2, step))
    u, v = u.ravel(), v.ravel()
    c, s = math.cos(yaw), math.sin(yaw)
    pts = np.column_stack([cx + u * c - v * s, cy + u * s + v * c, np.full(u.size, z)])
    if rng is not None:
        pts[:, 2] += rng.normal(0, 0.001, len(pts))
    return pts, np.tile(np.array(color, np.uint8), (len(pts), 1))


def striker(x, y, yaw, base_z, rng):
    """Disk (r 4.5 cm, 1.5 cm thick) + cube with a blue 4x4 cm top, TOTAL_H tall."""
    disk, dc = patch(x, y, base_z + 0.015, 0.09, 0.09, 0.0, BLACK, rng=rng)
    keep = np.hypot(disk[:, 0] - x, disk[:, 1] - y) <= 0.045
    top, tc = patch(x, y, base_z + TOTAL_H, 0.04, 0.04, yaw, BLUE, rng=rng)
    return [(disk[keep], dc[keep]), (top, tc)]


def scene(strikers=((0.10, 0.62, 0.4),), decoys=(), seed=0):
    """Lower table everywhere; air hockey table covers y < 0.55 with blue marks on it."""
    rng = np.random.default_rng(seed)
    low, lc = patch(0.1, 0.55, LOW_Z, 0.7, 0.5, 0.0, WHITE, step=0.004, rng=rng)
    low_keep = low[:, 1] >= 0.55
    parts = [(low[low_keep], lc[low_keep]),
             patch(0.1, 0.43, AH_Z, 0.7, 0.24, 0.0, WHITE, step=0.004, rng=rng),
             patch(0.0, 0.43, AH_Z + 0.001, 0.01, 0.2, 0.0, BLUE, rng=rng),      # center line
             patch(0.3, 0.40, AH_Z + 0.001, 0.04, 0.04, 0.3, BLUE, rng=rng)]     # 4x4 blue decal
    for (x, y, yaw) in strikers:
        parts += striker(x, y, yaw, LOW_Z, rng)
    for (x, y, h) in decoys:   # blue 4x4 square on a box of height h on the lower table
        parts.append(patch(x, y, LOW_Z + h, 0.04, 0.04, 0.0, BLUE, rng=rng))
    pts = np.vstack([p for p, _ in parts])
    rgb = np.vstack([c for _, c in parts])
    return pts, rgb_to_hsv_opencv(rgb)


def test_hsv_matches_opencv_scale():
    hsv = rgb_to_hsv_opencv(np.array([[0, 0, 255], [255, 0, 0], [0, 255, 0], [0, 0, 0]], np.uint8))
    assert hsv.tolist() == [[120, 255, 255], [0, 255, 255], [60, 255, 255], [0, 0, 0]]


def test_unpack_rgb():
    packed = np.array([(10 << 16) | (20 << 8) | 30], np.uint32).view(np.float32)
    assert unpack_realsense_rgb(packed).tolist() == [[10, 20, 30]]


def test_fit_square_yaw_and_size():
    pts, _ = patch(0.2, -0.1, 0, 0.04, 0.04, math.radians(25), BLUE, step=0.002)
    cx, cy, yaw, a, b = fit_square(pts[:, :2])
    assert cx == pytest.approx(0.2, abs=0.002) and cy == pytest.approx(-0.1, abs=0.002)
    assert math.degrees(yaw) == pytest.approx(25, abs=2)
    assert a == pytest.approx(0.04, abs=0.004) and b == pytest.approx(0.04, abs=0.004)


def test_finds_striker_and_ignores_table_blue():
    pts, hsv = scene()
    res = detect_striker(pts, hsv, DetectorParams())
    assert res.ok, res.reason
    s = res.striker
    assert (s.x, s.y) == (pytest.approx(0.10, abs=0.003), pytest.approx(0.62, abs=0.003))
    assert s.top_z == pytest.approx(LOW_Z + TOTAL_H, abs=0.003)
    assert res.table_z == pytest.approx(LOW_Z, abs=0.003)   # LOWER table, not the air hockey one
    assert math.degrees(s.yaw) == pytest.approx(math.degrees(0.4), abs=2)
    rejected = [b for b in res.blobs if not b.accepted]
    assert any('not raised' in b.reason for b in rejected)  # the 4x4 decal on the AH table


def test_blue_decal_at_edge_of_air_hockey_table_rejected():
    # Lower table is 6.6 cm below this decal on one side, close to the striker's 6.2 cm,
    # so only the "raised" check can reject it.
    pts, hsv = scene(strikers=())
    decal, dc = patch(-0.2, 0.52, AH_Z + 0.001, 0.04, 0.04, 0.0, BLUE)
    hsv = np.vstack([hsv, rgb_to_hsv_opencv(dc)])
    pts = np.vstack([pts, decal])
    res = detect_striker(pts, hsv, DetectorParams())
    assert not res.ok
    assert any('not raised' in b.reason for b in res.blobs)


def test_blue_square_at_wrong_height_rejected():
    pts, hsv = scene(strikers=(), decoys=((0.25, 0.65, 0.03),))
    res = detect_striker(pts, hsv, DetectorParams())
    assert not res.ok and 'no surface' in res.reason


def test_wrong_size_rejected():
    pts, hsv = scene()
    res = detect_striker(pts, hsv, DetectorParams(square_size=0.08))
    assert not res.ok and 'none is the striker' in res.reason


def test_two_strikers_refuses_to_guess():
    pts, hsv = scene(strikers=((-0.1, 0.65, 0.0), (0.3, 0.68, 0.2)))
    res = detect_striker(pts, hsv, DetectorParams())
    assert not res.ok and 'refusing' in res.reason


# ------------------------------------------------------------------ pick_math
def test_grasp_yaw_picks_smallest_wrist_turn():
    current = tool_down_quat(math.radians(80), DOWN)
    yaw = choose_grasp_yaw(math.radians(5), 0.0, current, DOWN)   # 5, 95, 185, ... equivalent
    assert math.degrees(yaw) == pytest.approx(95)
    assert quat_angle(tool_down_quat(yaw, DOWN), current) == pytest.approx(math.radians(15), abs=1e-6)


def test_pick_heights_and_floor():
    h = pick_heights(top_z=-0.10, table_z=-0.15, pre_grasp_clearance=0.06, grasp_depth=0.015,
                     lift_height=0.1, min_tip_above_table=0.02)
    assert h.grasp_tip_z == pytest.approx(-0.115) and not h.warnings
    h = pick_heights(top_z=-0.10, table_z=-0.15, pre_grasp_clearance=0.06, grasp_depth=0.04,
                     lift_height=0.1, min_tip_above_table=0.02)
    assert h.grasp_tip_z == pytest.approx(-0.13) and h.warnings     # clamped to the floor
    with pytest.raises(ValueError):
        pick_heights(-0.14, -0.15, 0.06, 0.015, 0.1, 0.02)


def test_average_detections_wraps_yaw():
    s = [(0.1, 0.2, -0.1, math.radians(89), -0.15), (0.1, 0.2, -0.1, math.radians(1), -0.15)]
    (x, y, top, yaw, table), spread = average_detections(s)
    assert spread == pytest.approx(0)
    assert min(yaw, math.pi / 2 - yaw) < math.radians(0.5)   # ~0 deg, not 45


def test_tool_down_points_wrist_z_down():
    for yaw in (0.0, 0.7, -2.0):
        z = quat_rotate(tool_down_quat(yaw, DOWN), (0, 0, 1))
        assert z == pytest.approx((0, 0, -1), abs=1e-9)


def test_camera_over_target():
    q = tool_down_quat(math.radians(30), DOWN)
    cam = (-0.025, 0.13, 0.0)
    wx, wy = wrist_xy_with_camera_over((0.2, 0.6), q, cam)
    cx, cy, _ = quat_rotate(q, cam)
    assert (wx + cx, wy + cy) == (pytest.approx(0.2), pytest.approx(0.6))
    assert math.hypot(cx, cy) == pytest.approx(math.hypot(*cam[:2]))   # horizontal offset


def test_tool_offset_rotates_with_wrist():
    q0, q90 = tool_down_quat(0.0, DOWN), tool_down_quat(math.pi / 2, DOWN)
    a = tool_offset_to_base(q0, 0.001, 0.0)
    b = tool_offset_to_base(q90, 0.001, 0.0)
    assert math.hypot(*a) == pytest.approx(0.001) and math.hypot(*b) == pytest.approx(0.001)
    assert a[0] * b[0] + a[1] * b[1] == pytest.approx(0, abs=1e-12)   # 90 deg apart


def test_side_margin():
    assert side_margin(0.049, 0.04) == pytest.approx(0.0045)
    assert side_margin(0.049, 0.04, math.radians(10)) < 0.002          # yaw error eats it fast
