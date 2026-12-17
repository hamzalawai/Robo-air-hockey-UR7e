"""Play safety box for the striker CENTER, set in the TABLE frame (pure Python, no ROS).

The box is measured from the table ArUco tags (marker_layout.yaml), so it stays right
when the robot or the camera moves: only the base_link -> table registration changes.

    TABLE frame: origin = center of the playing surface, +x toward the opponent's goal,
    +y to the left when standing behind the robot's goal, z up (see marker_layout.yaml).

``box_in_base`` turns it into a convex base_link polygon (CCW) for ``WorkspaceLimits``.
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import yaml

Point = Tuple[float, float]


@dataclass(frozen=True)
class PlayBox:
    """x_min..x_max, y_min..y_max in the TABLE frame (m), for the striker center."""
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    goal_corner_cut: float = 0.0

    def __post_init__(self):
        if not (all(map(math.isfinite, (self.x_min, self.x_max, self.y_min, self.y_max))) and
                0 <= self.goal_corner_cut < min(self.x_max - self.x_min, (self.y_max - self.y_min) / 2)):
            raise ValueError(f'invalid play box {self}')

    def corners(self) -> List[Point]:
        """CCW in the table frame."""
        d = self.goal_corner_cut
        if d:
            return [(self.x_min + d, self.y_min), (self.x_max, self.y_min),
                    (self.x_max, self.y_max), (self.x_min + d, self.y_max),
                    (self.x_min, self.y_max - d), (self.x_min, self.y_min + d)]
        return [(self.x_min, self.y_min), (self.x_max, self.y_min),
                (self.x_max, self.y_max), (self.x_min, self.y_max)]

    def contains(self, x: float, y: float) -> bool:
        low, high = self.y_bounds(x)
        return self.x_min <= x <= self.x_max and low - 1e-12 <= y <= high + 1e-12

    def clears_goal_corners(self, x, y):
        distance = x - self.x_min + min(y - self.y_min, self.y_max - y)
        return not self.goal_corner_cut or distance >= self.goal_corner_cut - 1e-12

    def y_bounds(self, x):
        inset = max(0., self.goal_corner_cut - (x - self.x_min))
        return self.y_min + inset, self.y_max - inset

    def clamp(self, x, y):
        x = min(self.x_max, max(self.x_min, x))
        low, high = self.y_bounds(x)
        return x, min(high, max(low, y))

    def warm_targets(self, origin):
        """Near, middle and far endpoints on eight rays, interleaved by distance."""
        if not self.contains(*origin):
            return []
        targets = []
        for radius in (.04, .09, math.inf):
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0),
                           (-1, -1), (-1, 1), (1, -1), (1, 1)):
                span = math.hypot(dx, dy)
                dx, dy = dx / span, dy / span
                x, y = origin
                extent = min((self.x_max - x) / dx if dx > 0 else (self.x_min - x) / dx if dx < 0 else math.inf,
                             (self.y_max - y) / dy if dy > 0 else (self.y_min - y) / dy if dy < 0 else math.inf)
                if self.goal_corner_cut:
                    for gap, rate in ((x-self.x_min + y-self.y_min, dx+dy),
                                      (x-self.x_min + self.y_max-y, dx-dy)):
                        if rate < 0:
                            extent = min(extent, (gap - self.goal_corner_cut) / -rate)
                distance = min(radius, extent - .001)
                point = (x + dx * distance, y + dy * distance)
                if distance > .005 and point not in targets:
                    targets.append(point)
        return targets


def from_params(get) -> 'PlayBox | None':
    """``get(name)`` -> value for play_box.x_min etc. None if not configured (all 0)."""
    values = [float(get(f'play_box.{k}')) for k in ('x_min', 'x_max', 'y_min', 'y_max')]
    cut = get('play_box.goal_corner_cut') or 0.0
    if not any(values) and not cut:
        return None
    return PlayBox(*values, goal_corner_cut=float(cut))


def load_registration(path) -> Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]:
    """(translation, rotation_xyzw) of base_link -> table from table_to_base_aruco's YAML."""
    data = yaml.safe_load(Path(path).expanduser().read_text(encoding='utf-8'))
    if not isinstance(data, dict) or (data.get('parent_frame'), data.get('child_frame')) != (
            'base_link', 'table'):
        raise ValueError(f'{path}: not a base_link -> table registration')
    t = tuple(float(v) for v in data['translation'])
    q = tuple(float(v) for v in data['rotation_xyzw'])
    if len(t) != 3 or len(q) != 4 or not all(map(math.isfinite, (*t, *q))) or \
            not math.isclose(math.hypot(*q), 1.0, abs_tol=1e-4):
        raise ValueError(f'{path}: invalid translation or rotation')
    return t, q


def rotate(q, v):
    """Rotate vector v by unit quaternion q = (x, y, z, w)."""
    x, y, z, w = q
    vx, vy, vz = v
    # v + 2 w (u x v) + 2 u x (u x v), u = (x, y, z)
    cx, cy, cz = y * vz - z * vy, z * vx - x * vz, x * vy - y * vx
    ccx, ccy, ccz = y * cz - z * cy, z * cx - x * cz, x * cy - y * cx
    return (vx + 2 * (w * cx + ccx), vy + 2 * (w * cy + ccy), vz + 2 * (w * cz + ccz))


def table_to_base(point, translation, rotation):
    """A table-frame (x, y, z) point in base_link."""
    r = rotate(rotation, point)
    return tuple(r[i] + translation[i] for i in range(3))


def base_to_table(point, translation, rotation):
    x, y, z, w = rotation
    return rotate((-x, -y, -z, w), tuple(p - t for p, t in zip(point, translation)))


def signed_area(poly: Sequence[Point]) -> float:
    return 0.5 * sum(poly[i][0] * poly[(i + 1) % len(poly)][1] -
                     poly[(i + 1) % len(poly)][0] * poly[i][1] for i in range(len(poly)))


def box_in_base(box: PlayBox, translation, rotation, z: float = 0.0) -> Tuple[Point, ...]:
    """The box's corners in base_link x/y (at table height z), CCW."""
    poly = [table_to_base((x, y, z), translation, rotation)[:2] for x, y in box.corners()]
    if signed_area(poly) < 0:
        poly.reverse()
    return tuple(poly)


def clip_convex(subject: Sequence[Point], clip: Sequence[Point]) -> Tuple[Point, ...]:
    """Intersection of two convex CCW polygons (Sutherland-Hodgman). Empty if disjoint."""
    output = list(subject)
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        inside = lambda p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0
        source, output = output, []
        for j in range(len(source)):
            p, q = source[j], source[(j + 1) % len(source)]
            if inside(q):
                if not inside(p):
                    output.append(_intersect(p, q, a, b))
                output.append(q)
            elif inside(p):
                output.append(_intersect(p, q, a, b))
        if not output:
            break
    return tuple(output)


def _intersect(p, q, a, b):
    dx, dy = q[0] - p[0], q[1] - p[1]
    ex, ey = b[0] - a[0], b[1] - a[1]
    denom = dx * ey - dy * ex
    t = ((a[0] - p[0]) * ey - (a[1] - p[1]) * ex) / denom
    return p[0] + t * dx, p[1] + t * dy
