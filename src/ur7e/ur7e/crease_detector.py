"""Find the red semicircle (goal crease) at the robot's end of the air hockey table.

Pure numpy (no rclpy / cv2) so it can be unit-tested offline.

Steps:
  1. Red points (hue wraps around 0 in HSV, so two hue ranges).
  2. Group them into blobs in 3D (grid flood fill).
  3. For each blob, fit a circle in x/y with RANSAC (robust to stray red points),
     then refine with least squares on the inliers.
  4. Keep it only if it is a SEMIcircle: radius in range, the inliers cover at
     least ``min_span_deg`` of arc but not a full circle (a straight red center
     line fits a huge radius, a full face-off circle has no "front").
  5. The TABLE ENDS behind it: a crease's center sits on the goal line, so just
     behind the center (opposite the front) the camera must see points that are
     NOT at the table surface height (lower table, goal opening, end rail). Half
     of a full circle (e.g. cut off by the edge of the camera view) has table, or
     nothing visible, behind its center and is rejected.
  6. If several pass, the one whose center is closest to the robot base wins
     (the crease at the robot's end, not the opponent's).

Front point = circle center + radius * (mean direction of the arc's points):
the middle of the arc, on the table's center line, farthest from the goal.
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ur7e.safety import inside_convex
from ur7e.striker_detector import cluster_grid


@dataclass
class CreaseParams:
    # HSV of the red line (OpenCV scale). Red wraps: H <= h_low_max OR H >= h_high_min
    h_low_max: int = 10
    h_high_min: int = 170
    s_min: int = 100
    v_min: int = 50
    radius: float = 0.0            # m, crease radius if measured (0 = unknown, use min/max)
    radius_tol: float = 0.2        # +/- fraction when ``radius`` is set
    radius_min: float = 0.03
    radius_max: float = 0.30
    min_points: int = 80
    inlier_tol: float = 0.006      # m, distance from the circle that counts as "on it"
    ransac_iters: int = 200
    min_span_deg: float = 120.0    # arc must cover at least this much ...
    min_mean_len: float = 0.35     # ... and be one-sided (semicircle ~0.64, full circle ~0)
    behind_offset: float = 0.75    # look this many radii behind the center ...
    behind_radius: float = 0.33    # ... within this many radii of that spot
    behind_level_tol: float = 0.01 # m, "at the table surface" = within this of the red line
    max_behind_level: float = 0.3  # at most this fraction of the points there at surface height
    min_behind_points: int = 30    # and the camera must actually see that spot
    cluster_cell: float = 0.01
    cluster_z_cell: float = 0.01
    max_range: float = 1.2
    flat_tol: float = 0.008        # m, keep red points this close to the cluster's main height
                                   # (0 = off): drops red objects touching the painted line


@dataclass
class CreaseResult:
    ok: bool
    reason: str
    cx: float = 0.0
    cy: float = 0.0
    radius: float = 0.0
    front_x: float = 0.0
    front_y: float = 0.0
    dir_x: float = 0.0             # unit vector center -> front point
    dir_y: float = 0.0
    surface_z: float = 0.0         # height of the painted line = air hockey table surface
    span_deg: float = 0.0
    num_points: int = 0
    indices: np.ndarray = field(default_factory=lambda: np.zeros(0, int), repr=False)
    red_indices: np.ndarray = field(default_factory=lambda: np.zeros(0, int), repr=False)
    rejected: List[str] = field(default_factory=list)


def circle_from_3(p):
    (x1, y1), (x2, y2), (x3, y3) = p
    d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-12:
        return None
    s1, s2, s3 = x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3
    cx = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d
    cy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d
    return cx, cy, math.hypot(x1 - cx, y1 - cy)


def circle_lsq(xy):
    """Algebraic (Kasa) least-squares circle: x^2 + y^2 = 2a x + 2b y + c."""
    A = np.column_stack([2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))])
    rhs = (xy ** 2).sum(axis=1)
    (a, b, c), *_ = np.linalg.lstsq(A, rhs, rcond=None)
    return float(a), float(b), float(math.sqrt(max(c + a * a + b * b, 0.0)))


def ransac_circle(xy, prm: CreaseParams, rng):
    r_lo, r_hi = prm.radius_min, prm.radius_max
    if prm.radius > 0:
        r_lo, r_hi = prm.radius * (1 - prm.radius_tol), prm.radius * (1 + prm.radius_tol)
    best, best_n = None, 0
    for _ in range(prm.ransac_iters):
        c = circle_from_3(xy[rng.choice(len(xy), 3, replace=False)])
        if c is None or not r_lo <= c[2] <= r_hi:
            continue
        n = int((np.abs(np.hypot(xy[:, 0] - c[0], xy[:, 1] - c[1]) - c[2]) <= prm.inlier_tol).sum())
        if n > best_n:
            best, best_n = c, n
    if best is None:
        return None, None
    inl = np.abs(np.hypot(xy[:, 0] - best[0], xy[:, 1] - best[1]) - best[2]) <= prm.inlier_tol
    cx, cy, r = circle_lsq(xy[inl])
    if not r_lo <= r <= r_hi:
        return None, None
    inl = np.abs(np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) - r) <= prm.inlier_tol
    return (cx, cy, r), inl


def detect_crease(points: np.ndarray, hsv: np.ndarray, prm: CreaseParams = CreaseParams(),
                  base_xy=(0.0, 0.0), seed: int = 0, region=None) -> CreaseResult:
    """points: (N, 3) in base_link; hsv: (N, 3) uint8 in the same order.

    ``region`` (optional convex CCW base_link x/y polygon, e.g. the play box): the
    semicircle's front point must lie inside it. The far end of the table has an
    identical semicircle; this keeps the robot from ever choosing that one."""
    rng = np.random.default_rng(seed)
    in_range = np.hypot(points[:, 0], points[:, 1]) <= prm.max_range
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    red = in_range & ((h <= prm.h_low_max) | (h >= prm.h_high_min)) & (s >= prm.s_min) & (v >= prm.v_min)
    red_idx = np.flatnonzero(red)
    res = CreaseResult(False, '', red_indices=red_idx)
    if len(red_idx) < prm.min_points:
        res.reason = f'only {len(red_idx)} red points in view'
        return res

    cands = []
    cells = (prm.cluster_cell, prm.cluster_cell, prm.cluster_z_cell)
    for idx in cluster_grid(points[red_idx], cells):
        if len(idx) < prm.min_points:
            continue
        pidx = red_idx[idx]
        if prm.flat_tol > 0:
            # The painted line is flat. Red things touching it (the striker's red base, whose
            # sides span many heights) join the same cluster: keep only the points at the
            # cluster's most common height, where the line is.
            z = points[pidx, 2]
            bins = np.floor(z / prm.flat_tol).astype(int)
            values, counts = np.unique(bins, return_counts=True)
            mode = (values[np.argmax(counts)] + 0.5) * prm.flat_tol
            pidx = pidx[np.abs(z - mode) <= prm.flat_tol]
            if len(pidx) < prm.min_points:
                continue
        xy = points[pidx, :2]
        circle, inl = ransac_circle(xy, prm, rng)
        if circle is None:
            res.rejected.append(f'{len(pidx)} red points: no circle of the right radius')
            continue
        cx, cy, r = circle
        n_in = int(inl.sum())
        if n_in < prm.min_points or n_in < 0.5 * len(pidx):
            res.rejected.append(f'{len(pidx)} red points: only {n_in} on a circle')
            continue
        ang = np.arctan2(xy[inl, 1] - cy, xy[inl, 0] - cx)
        u = np.column_stack([np.cos(ang), np.sin(ang)]).mean(axis=0)
        mean_len = float(np.hypot(*u))
        if mean_len < prm.min_mean_len:
            res.rejected.append(f'r={r * 100:.1f} cm circle is not one-sided (full circle?)')
            continue
        d = u / mean_len
        rel = np.angle(np.exp(1j * (ang - math.atan2(d[1], d[0]))))   # (-pi, pi] around d
        span = math.degrees(float(np.percentile(rel, 98) - np.percentile(rel, 2)))
        if span < prm.min_span_deg:
            res.rejected.append(f'r={r * 100:.1f} cm arc only spans {span:.0f} deg '
                                f'(need {prm.min_span_deg:.0f}; is it all in view?)')
            continue
        # table must END behind the center (goal line), not continue (full circle)
        line_z = float(np.median(points[pidx[inl], 2]))
        bx, by = cx - d[0] * prm.behind_offset * r, cy - d[1] * prm.behind_offset * r
        near = in_range & (np.hypot(points[:, 0] - bx, points[:, 1] - by) <= prm.behind_radius * r)
        n_near = int(near.sum())
        if n_near < prm.min_behind_points:
            res.rejected.append(f'r={r * 100:.1f} cm arc at ({cx:.3f}, {cy:.3f}): can\'t see '
                                f'behind its center ({n_near} points; goal end out of view?)')
            continue
        level = float((np.abs(points[near, 2] - line_z) <= prm.behind_level_tol).mean())
        if level > prm.max_behind_level:
            res.rejected.append(f'r={r * 100:.1f} cm arc at ({cx:.3f}, {cy:.3f}): table continues '
                                f'behind its center ({level * 100:.0f}% level): part of a full circle')
            continue
        if region is not None and not inside_convex(region, cx + r * d[0], cy + r * d[1]):
            res.rejected.append(f'r={r * 100:.1f} cm arc at ({cx:.3f}, {cy:.3f}): front point '
                                'not in the robot half (the other end of the table?)')
            continue
        dist = math.hypot(cx - base_xy[0], cy - base_xy[1])
        cands.append((dist, cx, cy, r, d, span, pidx[inl]))

    if not cands:
        res.reason = 'no red semicircle: ' + ('; '.join(res.rejected) or 'no red blobs')
        return res
    dist, cx, cy, r, d, span, inl_idx = min(cands, key=lambda c: c[0])
    res.ok, res.reason = True, 'ok'
    res.cx, res.cy, res.radius = cx, cy, r
    res.dir_x, res.dir_y = float(d[0]), float(d[1])
    res.front_x, res.front_y = cx + r * float(d[0]), cy + r * float(d[1])
    res.surface_z = float(np.median(points[inl_idx, 2]))
    res.span_deg, res.num_points, res.indices = span, len(inl_idx), inl_idx
    return res
