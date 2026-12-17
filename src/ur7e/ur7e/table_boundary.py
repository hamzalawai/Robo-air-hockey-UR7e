"""Where may the striker's center go? Found from the wrist camera's point cloud.

Pure numpy (no rclpy / cv2) so it can be unit-tested offline.

    1. Surface height: from the red crease (already detected reliably), so the
       lower table and anything else can't be mistaken for the playing surface.
    2. Playing surface: points at that height (+/- ``surf_tol``) that are NOT black
       (the thick black wall), grouped, keeping the group under the crease.
    3. Center line: red points on the surface (minus the crease's own points) fitted
       with a RANSAC line. The robot's half is the side the crease is on.
    4. Safe region for the striker CENTER = convex hull of the robot-half surface,
       every edge moved inward by ``striker_radius + clearance``, and the center line
       moved toward the robot by the same amount. A convex polygon, so the curved
       corners are followed instead of cut off by a box.
Parts of the table the camera never saw simply make the region smaller (safe side).
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from ur7e.crease_detector import CreaseParams, detect_crease
from ur7e.striker_detector import cluster_grid

Point = Tuple[float, float]


@dataclass
class BoundaryParams:
    striker_radius: float = 0.0275   # m (measured)
    clearance: float = 0.01          # m, extra gap to walls and the center line
    surf_tol: float = 0.008          # m, "on the playing surface"
    dark_v: int = 60                 # HSV value below this = black wall, not surface
    voxel: float = 0.005             # m, downsampling of the merged cloud
    cluster_cell: float = 0.01       # m, grouping of surface points
    line_inlier_tol: float = 0.006   # m
    line_min_len: float = 0.15       # m, the center line must be at least this long in view
    line_iters: int = 300
    crease_exclude: float = 0.015    # m, red points this close to the crease circle aren't line


@dataclass
class BoundaryResult:
    ok: bool
    reason: str
    surface_z: float = 0.0
    hull: List[Point] = field(default_factory=list)        # robot-half surface outline (CCW)
    safe: List[Point] = field(default_factory=list)        # region for the striker center (CCW)
    line_point: Point = (0.0, 0.0)
    line_dir: Point = (1.0, 0.0)
    robot_normal: Point = (0.0, 1.0)                       # unit normal of the line, robot side
    crease_front: Point = (0.0, 0.0)
    line_extent: Tuple[Point, Point] = ((0.0, 0.0), (0.0, 0.0))


# ------------------------------------------------------------------ geometry
def voxel_downsample(pts, hsv, cell):
    keys = np.floor(pts / cell).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[idx], hsv[idx]


def convex_hull(xy) -> List[Point]:
    """Andrew's monotone chain. Returns CCW vertices, no repeat."""
    p = sorted(set(map(tuple, np.round(np.asarray(xy, float), 6))))
    if len(p) < 3:
        return p

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for q in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in reversed(p):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return lower[:-1] + upper[:-1]


def clip_halfplane(poly: List[Point], n: Point, c: float) -> List[Point]:
    """Keep the part of ``poly`` with n . p >= c (Sutherland-Hodgman, one edge)."""
    out = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        da = n[0] * a[0] + n[1] * a[1] - c
        db = n[0] * b[0] + n[1] * b[1] - c
        if da >= 0:
            out.append(a)
        if (da >= 0) != (db >= 0):
            t = da / (da - db)
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return out


def inset_convex(poly: List[Point], d: float, extra=()) -> List[Point]:
    """Points of convex CCW ``poly`` at least ``d`` from every edge, also satisfying the
    extra half-planes (n, c): n . p >= c."""
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    big = 10.0
    region = [(min(xs) - big, min(ys) - big), (max(xs) + big, min(ys) - big),
              (max(xs) + big, max(ys) + big), (min(xs) - big, max(ys) + big)]
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        ex, ey = b[0] - a[0], b[1] - a[1]
        L = math.hypot(ex, ey)
        if L < 1e-9:
            continue
        n = (-ey / L, ex / L)                 # left normal = inside for CCW
        region = clip_halfplane(region, n, n[0] * a[0] + n[1] * a[1] + d)
        if not region:
            return []
    for n, c in extra:
        region = clip_halfplane(region, n, c)
        if not region:
            return []
    return region


def polygon_area(poly) -> float:
    return 0.5 * abs(sum(poly[i][0] * poly[(i + 1) % len(poly)][1]
                         - poly[(i + 1) % len(poly)][0] * poly[i][1] for i in range(len(poly))))


def ransac_line(xy, tol, iters, rng):
    best, best_n = None, 0
    for _ in range(iters):
        i, j = rng.choice(len(xy), 2, replace=False)
        d = xy[j] - xy[i]
        L = np.hypot(*d)
        if L < 0.02:
            continue
        n = np.array([-d[1], d[0]]) / L
        inl = np.abs((xy - xy[i]) @ n) <= tol
        if inl.sum() > best_n:
            best, best_n = inl, int(inl.sum())
    if best is None:
        return None
    pts = xy[best]
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c)       # refine: principal direction of inliers
    d = vt[0]
    n = np.array([-d[1], d[0]])
    inl = np.abs((xy - c) @ n) <= tol
    return c, d, inl


# ------------------------------------------------------------------ main
def compute_boundary(points: np.ndarray, hsv: np.ndarray,
                     prm: BoundaryParams = BoundaryParams(),
                     crease_prm: CreaseParams = CreaseParams(), seed: int = 0,
                     crease=None) -> BoundaryResult:
    """``crease``: a CreaseResult found in ONE snapshot. Merged snapshots from several
    poses are slightly misaligned (camera calibration), which smears the arc, so the
    crease is best detected per snapshot; if None it is searched in ``points``."""
    rng = np.random.default_rng(seed)
    pts, hsv = voxel_downsample(points, hsv, prm.voxel)

    cr = crease if crease is not None else detect_crease(pts, hsv, crease_prm)
    if not cr.ok:
        return BoundaryResult(False, f'red crease not found (needed for the surface height and '
                                     f'the robot side): {cr.reason}')
    z0 = cr.surface_z
    on_surf = np.abs(pts[:, 2] - z0) <= prm.surf_tol
    surf = on_surf & (hsv[:, 2] >= prm.dark_v)
    surf_idx = np.flatnonzero(surf)
    if len(surf_idx) < 200:
        return BoundaryResult(False, f'only {len(surf_idx)} playing-surface points')

    # surface group under the crease front point
    groups = cluster_grid(pts[surf_idx, :2], (prm.cluster_cell, prm.cluster_cell))
    front = np.array([cr.front_x, cr.front_y])
    d_front = np.hypot(pts[surf_idx, 0] - front[0], pts[surf_idx, 1] - front[1])
    k = int(np.argmin(d_front))
    table_idx = next(surf_idx[g] for g in groups if k in set(g.tolist()))

    # center line: red on the surface, not part of the crease
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    red = on_surf & ((h <= crease_prm.h_low_max) | (h >= crease_prm.h_high_min)) & \
        (s >= crease_prm.s_min) & (v >= crease_prm.v_min)
    off_crease = np.abs(np.hypot(pts[:, 0] - cr.cx, pts[:, 1] - cr.cy) - cr.radius) > prm.crease_exclude
    red_xy = pts[red & off_crease, :2]
    if len(red_xy) < 30:
        return BoundaryResult(False, f'center line not found: only {len(red_xy)} red points '
                                     'besides the crease. Is the red/white line in view?')
    fit = ransac_line(red_xy, prm.line_inlier_tol, prm.line_iters, rng)
    if fit is None:
        return BoundaryResult(False, 'center line not found (no line fit)')
    c, d, inl = fit
    t = (red_xy[inl] - c) @ d
    length = float(t.max() - t.min())
    if length < prm.line_min_len:
        return BoundaryResult(False, f'center line only {length * 100:.0f} cm long in view '
                                     f'(need {prm.line_min_len * 100:.0f}); show more of it')
    n = np.array([-d[1], d[0]])
    if (np.array([cr.cx, cr.cy]) - c) @ n < 0:
        n = -n                                # normal points to the robot's half
    if (front - c) @ n <= 0:
        return BoundaryResult(False, 'the crease is not on one side of the center line?')

    # robot half of the surface, its outline, and the safe region
    txy = pts[table_idx, :2]
    half = txy[(txy - c) @ n > 0]
    if len(half) < 100:
        return BoundaryResult(False, 'too little of the robot half of the table is visible')
    hull = convex_hull(half)
    dist = prm.striker_radius + prm.clearance
    safe = inset_convex(hull, dist, extra=[((float(n[0]), float(n[1])), float(c @ n) + dist)])
    if len(safe) < 3 or polygon_area(safe) < 1e-4:
        return BoundaryResult(False, 'the safe region is empty: is enough of the table visible?')
    return BoundaryResult(
        True, 'ok', surface_z=z0, hull=hull, safe=safe,
        line_point=(float(c[0]), float(c[1])), line_dir=(float(d[0]), float(d[1])),
        robot_normal=(float(n[0]), float(n[1])), crease_front=(cr.front_x, cr.front_y),
        line_extent=(tuple(map(float, c + t.min() * d)), tuple(map(float, c + t.max() * d))))
