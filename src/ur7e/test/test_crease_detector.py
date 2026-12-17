import math

import numpy as np
import pytest

from ur7e.crease_detector import CreaseParams, circle_lsq, detect_crease
from ur7e.striker_detector import rgb_to_hsv_opencv

AH_Z = -0.10
RED = (210, 30, 30)
WHITE = (230, 230, 230)


def arc(cx, cy, r, a0, a1, z, color=RED, width=0.008, step=0.002, rng=None):
    pts = []
    for a in np.arange(a0, a1, step / r):
        for w in np.arange(-width / 2, width / 2 + 1e-9, 0.002):
            pts.append((cx + (r + w) * math.cos(a), cy + (r + w) * math.sin(a), z))
    pts = np.array(pts)
    if rng is not None:
        pts[:, 2] += rng.normal(0, 0.001, len(pts))
    return pts, np.tile(np.array(color, np.uint8), (len(pts), 1))


def rect(x0, x1, y0, y1, z, color, step=0.004):
    x, y = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    pts = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, z)])
    return pts, np.tile(np.array(color, np.uint8), (len(pts), 1))


def table(extra=()):
    """Robot at base origin; table along +y. Our goal line at y=0.35, crease center (0, 0.35)."""
    rng = np.random.default_rng(1)
    parts = [rect(-0.25, 0.25, 0.35, 1.0, AH_Z, WHITE),
             rect(-0.25, 0.25, 0.15, 0.35, AH_Z - 0.066, WHITE),                 # lower table
             rect(-0.25, 0.25, 1.0, 1.2, AH_Z - 0.066, WHITE),                   #   (both ends)
             arc(0.0, 0.35, 0.08, 0.0, math.pi, AH_Z + 0.001, rng=rng),          # our crease
             arc(0.0, 1.0, 0.08, math.pi, 2 * math.pi, AH_Z + 0.001, rng=rng),   # opponent's
             rect(-0.25, 0.25, 0.672, 0.680, AH_Z + 0.001, RED, step=0.002)]     # center line
    parts += list(extra)
    pts = np.vstack([p for p, _ in parts])
    return pts, rgb_to_hsv_opencv(np.vstack([c for _, c in parts]))


def test_circle_lsq():
    a = np.linspace(0.2, 2.5, 50)
    cx, cy, r = circle_lsq(np.column_stack([0.1 + 0.07 * np.cos(a), -0.2 + 0.07 * np.sin(a)]))
    assert (cx, cy, r) == (pytest.approx(0.1), pytest.approx(-0.2), pytest.approx(0.07))


def test_finds_our_crease_front_point():
    pts, hsv = table()
    res = detect_crease(pts, hsv, CreaseParams())
    assert res.ok, res.reason
    assert (res.cx, res.cy) == (pytest.approx(0.0, abs=0.003), pytest.approx(0.35, abs=0.003))
    assert res.radius == pytest.approx(0.08, abs=0.003)
    # front point: on the center line, toward the table center (+y)
    assert (res.front_x, res.front_y) == (pytest.approx(0.0, abs=0.004),
                                          pytest.approx(0.43, abs=0.004))
    assert res.surface_z == pytest.approx(AH_Z, abs=0.003)
    assert res.span_deg > 150


def test_full_circle_is_not_a_crease():
    pts, hsv = table()
    keep = pts[:, 1] > 0.5                       # remove our crease from the scene ...
    ring = arc(0.0, 0.55, 0.06, 0.0, 2 * math.pi, AH_Z + 0.001)   # ... add a full circle
    pts = np.vstack([pts[keep], ring[0]])
    hsv = np.vstack([hsv[keep], rgb_to_hsv_opencv(ring[1])])
    res = detect_crease(pts, hsv, CreaseParams())
    # only the opponent's crease is a semicircle now
    assert res.ok and res.cy == pytest.approx(1.0, abs=0.005)
    assert any('not one-sided' in r for r in res.rejected)


def test_partial_arc_rejected():
    p, c = arc(0.0, 0.35, 0.08, 0.0, math.radians(70), AH_Z)
    res = detect_crease(p, rgb_to_hsv_opencv(c), CreaseParams(min_points=20))
    assert not res.ok and 'spans' in res.reason


def test_no_red():
    p, c = rect(-0.2, 0.2, 0.3, 0.6, AH_Z, WHITE)
    assert not detect_crease(p, rgb_to_hsv_opencv(c), CreaseParams()).ok


def test_half_of_a_full_circle_rejected():
    """Only half of a mid-table circle is visible (rest cut off): table is behind it."""
    pts, hsv = table()
    keep = ~((pts[:, 1] < 0.45) & (hsv[:, 0] < 20) & (hsv[:, 1] > 100))   # drop our crease
    half = arc(0.1, 0.52, 0.06, 0.0, math.pi, AH_Z + 0.001)      # half circle mid-table
    pts = np.vstack([pts[keep], half[0]])
    hsv = np.vstack([hsv[keep], rgb_to_hsv_opencv(half[1])])
    res = detect_crease(pts, hsv, CreaseParams())
    assert any('table continues' in r for r in res.rejected)
    assert res.ok and res.cy == pytest.approx(1.0, abs=0.005)    # only the opponent's crease


def test_cannot_see_behind_rejected():
    pts, hsv = table()
    keep = ~((pts[:, 1] < 0.35) & (pts[:, 2] < AH_Z - 0.03))     # lower table at our end unseen
    res = detect_crease(pts[keep], hsv[keep], CreaseParams())
    assert any("can't see behind" in r for r in res.rejected)


def test_region_rejects_the_far_end_semicircle():
    # two identical semicircles at opposite ends; only the one whose front is in the
    # region (the play box) may be chosen, even though the other is closer to the base
    import numpy as np
    from ur7e.crease_detector import CreaseParams, detect_crease

    def semicircle(cx, facing):
        a = np.linspace(-np.pi / 2, np.pi / 2, 400) + (0 if facing > 0 else np.pi)
        ring = [(cx + 0.05 * np.cos(t), 0.7 + 0.05 * np.sin(t), 0.0) for t in a]
        return np.array(ring)

    table = np.array([(x, y, 0.0) for x in np.arange(-0.4, 0.4, 0.01)
                      for y in np.arange(0.5, 0.9, 0.01)])
    near_end = semicircle(-0.30, +1)     # robot end, faces +x
    far_end = semicircle(0.30, -1)       # opponent end, faces -x
    # behind each arc there is no table (the goal end): drop table points beyond them
    table = table[(table[:, 0] > -0.32) & (table[:, 0] < 0.32)]
    pts = np.vstack([near_end, far_end, table])
    red = np.array([[0, 255, 255]] * (len(near_end) + len(far_end)))
    white = np.array([[0, 0, 255]] * len(table))
    hsv = np.vstack([red, white]).astype(np.uint8)
    prm = CreaseParams(min_behind_points=0, behind_offset=1.25)
    free = detect_crease(pts, hsv, prm, base_xy=(0.6, 0.7))          # far one is closer
    assert free.ok and free.cx > 0
    region = ((-0.40, 0.55), (-0.05, 0.55), (-0.05, 0.85), (-0.40, 0.85))
    boxed = detect_crease(pts, hsv, prm, base_xy=(0.6, 0.7), region=region)
    assert boxed.ok and boxed.cx < 0
    assert any('not in the robot half' in r for r in boxed.rejected)


def test_red_object_touching_the_line_is_ignored():
    """A red striker base touching the painted semicircle (its red sides span many heights)
    must not hide the semicircle: only the points at the line's height are fitted."""
    import numpy as np
    from dataclasses import replace
    from ur7e.crease_detector import CreaseParams, detect_crease

    a = np.linspace(-np.pi / 2, np.pi / 2, 400)
    arc = np.column_stack([-0.30 + 0.05 * np.cos(a), 0.7 + 0.05 * np.sin(a), np.zeros_like(a)])
    # red cylinder wall (the striker base) right at the arc's front, from 6 cm below to the line
    t = np.linspace(0, 2 * np.pi, 120)
    wall = np.array([(-0.22 + 0.03 * np.cos(u), 0.7 + 0.03 * np.sin(u), z)
                     for u in t for z in np.arange(-0.06, 0.001, 0.004)])
    table = np.array([(x, y, 0.0) for x in np.arange(-0.32, 0.3, 0.01)
                      for y in np.arange(0.5, 0.9, 0.01)])
    pts = np.vstack([arc, wall, table])
    hsv = np.vstack([np.tile([0, 255, 255], (len(arc) + len(wall), 1)),
                     np.tile([0, 0, 255], (len(table), 1))]).astype(np.uint8)
    prm = CreaseParams(min_behind_points=0, behind_offset=1.25)
    assert not detect_crease(pts, hsv, replace(prm, flat_tol=0.0)).ok      # merged: lost
    found = detect_crease(pts, hsv, prm)
    assert found.ok and abs(found.cx + 0.30) < 0.005 and abs(found.radius - 0.05) < 0.005
