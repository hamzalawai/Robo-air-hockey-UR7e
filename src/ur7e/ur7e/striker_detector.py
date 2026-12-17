"""Find the blue square on top of the striker's foam cube in a colored point cloud.

Pure numpy (no rclpy / cv2) so it can be unit-tested offline.

Setup: the striker stands on the LOWER (lab) table; the air hockey table sits on
that table and has blue parts of its own. So "blue" alone is not enough, and
neither is "the biggest flat surface" as a table height (that may be the air
hockey table). A blue blob is the striker only if ALL of these hold:

  1. Color:    blue in HSV (OpenCV scale: H 0-179, S/V 0-255).
  2. Blob:     its points touch each other in 3D (grid flood fill), so a raised
               square is never merged with flat blue marks it happens to be above.
  3. Shape:    a square whose side is ``square_size`` (+/- ``size_tol``).
  4. Raised:   right around the square (``clear_ring_min``..``clear_ring_max``)
               there is almost nothing at the square's own height: it's the top of
               a cube. A blue mark painted ON a table has table all around it.
  5. Support:  further out (``ring_min``..``ring_max``, outside the striker disk)
               there is a surface exactly ``total_height`` (cube top -> striker
               bottom) below the blue top: the lower table the striker stands on.
               (5 alone is not enough: the air hockey table is 6.6 cm tall, about
               the striker's 6.2 cm, so a mark near its edge could pass 5 but not 4.)

The measured support height is reported as ``table_z``: the surface the striker
stands on, which the pick uses for its fingertip safety floor.

If more than one blob passes, nothing is returned (we refuse to guess which one
to grab). The yaw of the square is found by rotating the blob and picking the
angle with the smallest bounding box, so the gripper can line up with its faces.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class DetectorParams:
    # HSV range of the blue square (same scale as lab 5's hsv_tuner)
    h_min: int = 100
    h_max: int = 130
    s_min: int = 120
    v_min: int = 50
    # geometry (meters)
    square_size: float = 0.04      # side of the blue square (measured 4 x 4 cm)
    size_tol: float = 0.35         # accept sides within +/- 35 % of square_size
    total_height: float = 0.062    # blue top -> bottom of the striker (measured 6.2 cm)
    height_tol: float = 0.015      # support surface must be within this of total_height
    clear_ring_min: float = 0.035  # just outside the square (half-diagonal of 4 cm = 2.8 cm)
    clear_ring_max: float = 0.05
    clear_tol: float = 0.015       # "at the square's height" = within this of its top
    max_clear_frac: float = 0.15   # at most this fraction of clear-ring points at that height
    ring_min: float = 0.06         # support ring around the square's center: start
    ring_max: float = 0.12         #   outside the striker disk, stay close to it
    min_support_points: int = 50   # points in the ring at the right height
    min_points: int = 30           # smallest blue blob worth considering
    cluster_cell: float = 0.005    # x/y grid cell for grouping points into blobs
    cluster_z_cell: float = 0.01   # z grid cell (keeps different heights apart)
    max_range: float = 1.2         # ignore points farther than this from base_link (x/y)


@dataclass
class Blob:
    x: float
    y: float
    top_z: float
    yaw: float
    side_a: float
    side_b: float
    num_points: int
    indices: np.ndarray = field(repr=False)
    accepted: bool = False
    reason: str = ''


@dataclass
class DetectionResult:
    ok: bool
    reason: str
    table_z: Optional[float] = None    # surface the striker stands on
    striker: Optional[Blob] = None
    blobs: List[Blob] = field(default_factory=list)     # every blue blob
    blue_indices: np.ndarray = field(default_factory=lambda: np.zeros(0, int), repr=False)


# --------------------------------------------------------------------- color
def rgb_to_hsv_opencv(rgb: np.ndarray) -> np.ndarray:
    """(N, 3) uint8 RGB -> (N, 3) uint8 HSV, same scale as cv2.COLOR_RGB2HSV."""
    c = rgb.astype(np.float32)
    r, g, b = c[:, 0], c[:, 1], c[:, 2]
    v = c.max(axis=1)
    mn = c.min(axis=1)
    d = v - mn
    s = np.where(v > 0, 255.0 * d / np.maximum(v, 1e-6), 0.0)
    dd = np.maximum(d, 1e-6)
    h = np.where(v == r, 60.0 * (g - b) / dd,
                 np.where(v == g, 120.0 + 60.0 * (b - r) / dd, 240.0 + 60.0 * (r - g) / dd))
    h = np.where(d == 0, 0.0, h)
    h = np.mod(h, 360.0) / 2.0
    return np.stack([np.round(h) % 180, np.round(s), v], axis=1).astype(np.uint8)


def unpack_realsense_rgb(rgb_field: np.ndarray) -> np.ndarray:
    """RealSense packs color into one float32 'rgb' field -> (N, 3) uint8 RGB."""
    packed = np.ascontiguousarray(rgb_field, dtype=np.float32).view(np.uint32)
    return np.stack([(packed >> 16) & 255, (packed >> 8) & 255, packed & 255],
                    axis=1).astype(np.uint8)


# ------------------------------------------------------------------ geometry
def cluster_grid(pts: np.ndarray, cells) -> List[np.ndarray]:
    """Group points whose grid cells touch (all neighbors, any dimension).

    ``cells`` = cell size per column of ``pts``. Returns index arrays.
    """
    if len(pts) == 0:
        return []
    keys = np.floor(pts / np.asarray(cells, dtype=float)).astype(np.int64)
    uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    lookup = {tuple(c): i for i, c in enumerate(uniq)}
    dim = uniq.shape[1]
    offsets = np.array(np.meshgrid(*[[-1, 0, 1]] * dim, indexing='ij')).reshape(dim, -1).T
    label = -np.ones(len(uniq), dtype=int)
    n_labels = 0
    for start in range(len(uniq)):
        if label[start] >= 0:
            continue
        label[start] = n_labels
        queue = deque([start])
        while queue:
            c = uniq[queue.popleft()]
            for off in offsets:
                j = lookup.get(tuple(c + off))
                if j is not None and label[j] < 0:
                    label[j] = n_labels
                    queue.append(j)
        n_labels += 1
    point_labels = label[inverse]
    return [np.flatnonzero(point_labels == k) for k in range(n_labels)]


def fit_square(xy: np.ndarray, step_deg: float = 1.0):
    """Smallest-area rotated box over yaw in [0, 90). Returns (cx, cy, yaw, side_a, side_b).

    Uses 2nd/98th percentiles instead of min/max so a few stray edge points
    (RealSense 'flying pixels') don't inflate the box.
    """
    mean = xy.mean(axis=0)
    p = xy - mean
    best = None
    for deg in np.arange(0.0, 90.0, step_deg):
        t = np.deg2rad(deg)
        c, s = np.cos(t), np.sin(t)
        u = p[:, 0] * c + p[:, 1] * s          # coordinates along the rotated axes
        v = -p[:, 0] * s + p[:, 1] * c
        ulo, uhi = np.percentile(u, [2, 98])
        vlo, vhi = np.percentile(v, [2, 98])
        area = (uhi - ulo) * (vhi - vlo)
        if best is None or area < best[0]:
            best = (area, t, ulo, uhi, vlo, vhi)
    _, t, ulo, uhi, vlo, vhi = best
    uc, vc = 0.5 * (ulo + uhi), 0.5 * (vlo + vhi)
    c, s = np.cos(t), np.sin(t)
    cx = mean[0] + uc * c - vc * s
    cy = mean[1] + uc * s + vc * c
    return float(cx), float(cy), float(t), float(uhi - ulo), float(vhi - vlo)


# ------------------------------------------------------------------ detector
def detect_striker(points: np.ndarray, hsv: np.ndarray,
                   prm: DetectorParams = DetectorParams()) -> DetectionResult:
    """points: (N, 3) in base_link; hsv: (N, 3) uint8 in the same order."""
    if len(points) == 0:
        return DetectionResult(False, 'empty point cloud')
    in_range = np.hypot(points[:, 0], points[:, 1]) <= prm.max_range
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    blue = in_range & (h >= prm.h_min) & (h <= prm.h_max) & (s >= prm.s_min) & (v >= prm.v_min)
    blue_idx = np.flatnonzero(blue)
    res = DetectionResult(False, '', blue_indices=blue_idx)
    if len(blue_idx) < prm.min_points:
        res.reason = f'only {len(blue_idx)} blue points in view'
        return res

    lo, hi = prm.square_size * (1 - prm.size_tol), prm.square_size * (1 + prm.size_tol)
    cells = (prm.cluster_cell, prm.cluster_cell, prm.cluster_z_cell)
    support_z = {}
    for idx in cluster_grid(points[blue_idx], cells):
        if len(idx) < prm.min_points:
            continue
        pidx = blue_idx[idx]
        cx, cy, yaw, a, b = fit_square(points[pidx, :2])
        top = float(np.median(points[pidx, 2]))
        blob = Blob(cx, cy, top, yaw, a, b, len(pidx), pidx)
        res.blobs.append(blob)
        if not (lo <= a <= hi and lo <= b <= hi):
            blob.reason = (f'size {a * 100:.1f} x {b * 100:.1f} cm, expected '
                           f'{prm.square_size * 100:.1f} cm')
            continue
        r = np.hypot(points[:, 0] - cx, points[:, 1] - cy)
        # raised check: (almost) nothing at the top's height right around the square
        clear = in_range & (r >= prm.clear_ring_min) & (r <= prm.clear_ring_max)
        n_clear = int(clear.sum())
        n_level = int((clear & (np.abs(points[:, 2] - top) <= prm.clear_tol)).sum())
        if n_clear and n_level / n_clear > prm.max_clear_frac:
            blob.reason = (f'not raised: {100 * n_level / n_clear:.0f}% of the points around it '
                           'are at its height (blue mark on a table?)')
            continue
        # support check: a surface total_height below the top, in a ring around it
        ring = in_range & (r >= prm.ring_min) & (r <= prm.ring_max)
        expected = top - prm.total_height
        near = ring & (np.abs(points[:, 2] - expected) <= prm.height_tol)
        n_near = int(near.sum())
        if n_near < prm.min_support_points:
            ring_z = points[ring, 2]
            below = (f'ring median {(top - np.median(ring_z)) * 100:.1f} cm below the top'
                     if ring_z.size else 'ring empty')
            blob.reason = (f'no surface {prm.total_height * 100:.1f} cm below it '
                           f'({n_near} points; {below})')
            continue
        blob.accepted, blob.reason = True, 'ok'
        support_z[id(blob)] = float(np.median(points[near, 2]))

    good = [bl for bl in res.blobs if bl.accepted]
    if len(good) == 1:
        res.ok, res.striker, res.reason = True, good[0], 'ok'
        res.table_z = support_z[id(good[0])]
    elif not res.blobs:
        res.reason = f'{len(blue_idx)} blue points but no blob of >= {prm.min_points} points'
    elif not good:
        res.reason = (f'{len(res.blobs)} blue blob(s), none is the striker: '
                      + '; '.join(bl.reason for bl in res.blobs))
    else:
        res.reason = f'{len(good)} blobs look like the striker, refusing to guess'
    return res
