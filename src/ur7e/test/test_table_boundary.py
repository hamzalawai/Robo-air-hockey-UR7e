import math

import numpy as np
import pytest

from ur7e.crease_detector import CreaseParams
from ur7e.safety import WorkspaceLimits, inside_convex, nearest_in_convex
from ur7e.striker_detector import rgb_to_hsv_opencv
from ur7e.table_boundary import (BoundaryParams, compute_boundary, convex_hull, inset_convex,
                                 polygon_area)

LOW_Z, SURF_Z = -0.17, -0.10
WHITE, BLACK, RED = (230, 230, 230), (15, 15, 15), (210, 30, 30)
# Table: x in [-0.15, 0.15], y in [0.45, 1.25] (robot end at y=0.45), corner radius 4 cm,
# center line at y = 0.85, our crease center (0, 0.45) r 4.7 cm (front point (0, 0.497)).
X0, X1, Y0, Y1, RC, YC = -0.15, 0.15, 0.45, 1.25, 0.04, 0.85
CREASE = CreaseParams(min_points=40)   # coarse synthetic grid: fewer points than the camera


def in_table(x, y, shrink=0.0):
    x0, x1, y0, y1, r = X0 + shrink, X1 - shrink, Y0 + shrink, Y1 - shrink, max(RC - shrink, 0)
    if not (x0 <= x <= x1 and y0 <= y <= y1):
        return False
    cx = min(max(x, x0 + r), x1 - r)
    cy = min(max(y, y0 + r), y1 - r)
    return math.hypot(x - cx, y - cy) <= r + 1e-12


def scene(occlude=False):
    rng = np.random.default_rng(3)
    P, Ccol = [], []
    for x in np.arange(-0.25, 0.25, 0.004):
        for y in np.arange(0.30, 1.35, 0.004):
            if in_table(x, y):
                if occlude and 0.0 < x < 0.06 and 0.6 < y < 0.66:
                    continue                              # held striker blocks the view
                col = WHITE
                if abs(math.hypot(x, y - Y0) - 0.047) < 0.004 and y > Y0:
                    col = RED                             # crease
                if abs(y - YC) < 0.004 and (int((x + 1) / 0.03) % 2 == 0):
                    col = RED                             # red/white dashed center line
                P.append((x, y, SURF_Z + rng.normal(0, 0.001)))
                Ccol.append(col)
            elif in_table(x, y, shrink=-0.03):            # 3 cm black wall, 2 cm tall
                P.append((x, y, SURF_Z + 0.02))
                Ccol.append(BLACK)
            else:                                         # lower table outside
                P.append((x, y, LOW_Z))
                Ccol.append(WHITE)
    return np.array(P), rgb_to_hsv_opencv(np.array(Ccol, np.uint8))


def dist_to_walls(x, y):
    """Distance from (x, y) inside the table to the table edge (rounded rectangle)."""
    lo, hi = 0.0, 0.2
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if in_table(x, y, shrink=mid) else (lo, mid)
    return lo


def test_hull_and_inset():
    sq = convex_hull([(0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0.5)])
    assert len(sq) == 4 and polygon_area(sq) == pytest.approx(1.0)
    inner = inset_convex(sq, 0.1)
    assert polygon_area(inner) == pytest.approx(0.64)
    half = inset_convex(sq, 0.1, extra=[((0.0, -1.0), -0.5)])     # y <= 0.5 too
    assert max(p[1] for p in half) == pytest.approx(0.5)


def test_region_inside_and_clamp():
    sq = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    assert inside_convex(sq, 0.5, 0.5) and not inside_convex(sq, 1.2, 0.5)
    x, y = nearest_in_convex(sq, 1.5, 0.5)
    assert (x, y) == (pytest.approx(1.0, abs=1e-5), pytest.approx(0.5, abs=1e-5))
    lim = WorkspaceLimits(-5, 5, -5, 5, z_min=0.0, region=sq)
    assert lim.is_safe(0.5, 0.5, 0.1) and not lim.is_safe(1.5, 0.5, 0.1)
    cx, cy, _, clamped = lim.clamp(1.5, 0.5, 0.1)
    assert clamped and lim.is_safe(cx, cy, 0.1)


@pytest.mark.parametrize('occlude', [False, True])
def test_boundary_keeps_striker_clear_of_walls_and_center_line(occlude):
    pts, hsv = scene(occlude)
    prm = BoundaryParams(voxel=0.004)                   # = the synthetic grid spacing
    res = compute_boundary(pts, hsv, prm, CREASE)
    assert res.ok, res.reason
    assert res.surface_z == pytest.approx(SURF_Z, abs=0.003)
    need = prm.striker_radius + prm.clearance
    # the zone is on the robot half, and every corner is far enough from walls and line
    for x, y in res.safe:
        assert in_table(x, y)
        assert dist_to_walls(x, y) >= need - 0.004            # 4 mm grid tolerance
        assert y <= YC - need + 0.004
    # and it's not uselessly small: reaches close to what's allowed
    xs, ys = [p[0] for p in res.safe], [p[1] for p in res.safe]
    assert min(xs) < X0 + need + 0.01 and max(xs) > X1 - need - 0.01
    assert max(ys) > YC - need - 0.01
    assert res.robot_normal[1] < -0.99                         # robot side is -y


def test_no_center_line_fails():
    pts, hsv = scene()
    red_line = (np.abs(pts[:, 1] - YC) < 0.005) & (hsv[:, 1] > 100)
    res = compute_boundary(pts[~red_line], hsv[~red_line], BoundaryParams(voxel=0.004), CREASE)
    assert not res.ok and 'center line' in res.reason
