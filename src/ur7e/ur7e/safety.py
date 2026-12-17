"""Workspace safety limits for the paddle (pure Python, no ROS imports needed).

Every point is the PADDLE position (bottom-center of the paddle) expressed in
the robot ``base_link`` frame, in meters. The limits are a box:

    x_min <= x <= x_max
    y_min <= y <= y_max
    z     >= z_min          (never push the paddle into the table)

Two ways to use them:

* ``check`` / ``is_safe``  -> REJECT an unsafe goal. Used for manual commands
  (``move_to_point``, ``/ur7e/goal_point``) where a bad number is probably a typo.
* ``clamp``                -> MOVE the goal to the nearest safe point. Used for
  ``PaddleTarget`` from the planner, where "as close as allowed" is the right
  thing for a goalie.

``check_path`` is used on the planned trajectory too (via forward kinematics in
``moveit_interface.py``), so a plan that swings the paddle into the table is
rejected even if its END point is safe.

The default numbers below are ARBITRARY placeholders. Measure the real table and
put the values in ``config/ur7e.yaml`` (parameters ``safety.x_min`` etc.).
"""

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

Point = Tuple[float, float]


def disk_inside_table(x, y, length, width, radius):
    """Check the entire circular striker against the rectangular inner rails."""
    return (all(map(math.isfinite, (x, y, length, width, radius))) and
            0 < 2 * radius < min(length, width) and
            abs(x) + radius <= length / 2 and abs(y) + radius <= width / 2)


def valid_joint_trajectory(traj):
    """Reject malformed positions, derivatives and non-increasing trajectory times."""
    size = len(traj.joint_names)
    if not size or len(set(traj.joint_names)) != size or not traj.points:
        return False
    previous = -1
    for point in traj.points:
        stamp = point.time_from_start
        ns = stamp.sec * 10**9 + stamp.nanosec
        if (not 0 <= stamp.nanosec < 10**9 or ns <= previous or
                len(point.positions) != size or
                any(len(values) not in (0, size) or not all(map(math.isfinite, values))
                    for values in (point.positions, point.velocities, point.accelerations, point.effort))):
            return False
        previous = ns
    return True


def inside_convex(region: Sequence[Point], x: float, y: float, eps: float = 1e-9) -> bool:
    """Is (x, y) inside the convex CCW polygon ``region`` (boundary counts)?"""
    n = len(region)
    for i in range(n):
        ax, ay = region[i]
        bx, by = region[(i + 1) % n]
        if (bx - ax) * (y - ay) - (by - ay) * (x - ax) < -eps:
            return False
    return True


def nearest_in_convex(region: Sequence[Point], x: float, y: float) -> Point:
    """(x, y) itself if inside, else the closest point on the polygon's boundary."""
    if inside_convex(region, x, y):
        return x, y
    best, best_d = None, math.inf
    n = len(region)
    for i in range(n):
        ax, ay = region[i]
        bx, by = region[(i + 1) % n]
        ex, ey = bx - ax, by - ay
        L2 = ex * ex + ey * ey
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((x - ax) * ex + (y - ay) * ey) / L2))
        px, py = ax + t * ex, ay + t * ey
        d = math.hypot(x - px, y - py)
        if d < best_d:
            best, best_d = (px, py), d
    # nudge a hair toward the inside so numerics never put it just outside
    cx = sum(p[0] for p in region) / n
    cy = sum(p[1] for p in region) / n
    return best[0] + 1e-6 * (cx - best[0]), best[1] + 1e-6 * (cy - best[1])

# Placeholder defaults (meters, base_link). TODO: replace after measuring the table.
DEFAULT_LIMITS = {
    'x_min': -0.30,
    'x_max': 0.30,
    'y_min': 0.30,
    'y_max': 0.80,
    'z_min': 0.05,
}


@dataclass(frozen=True)
class WorkspaceLimits:
    """Axis-aligned safe box for the paddle in base_link (no upper z limit), optionally
    plus a convex x/y ``region`` (CCW vertices), e.g. the measured table half from
    ``table_boundary``: then the paddle must be inside BOTH.

    ``xy_free_above`` (m, optional): at or above this z, only z is checked. For
    transit moves high over the table (``home_arm``), where the x/y walls don't
    matter. None (default) = x/y checked at every height."""

    x_min: float = DEFAULT_LIMITS['x_min']
    x_max: float = DEFAULT_LIMITS['x_max']
    y_min: float = DEFAULT_LIMITS['y_min']
    y_max: float = DEFAULT_LIMITS['y_max']
    z_min: float = DEFAULT_LIMITS['z_min']
    region: Optional[Tuple[Point, ...]] = None
    xy_free_above: Optional[float] = None

    def __post_init__(self):
        if not self.x_min < self.x_max:
            raise ValueError(f'x_min ({self.x_min}) must be < x_max ({self.x_max})')
        if not self.y_min < self.y_max:
            raise ValueError(f'y_min ({self.y_min}) must be < y_max ({self.y_max})')

    # ------------------------------------------------------------------ checks
    def violations(self, x: float, y: float, z: float) -> List[str]:
        """Return a human-readable reason for every limit (x, y, z) breaks. Empty = safe."""
        if not all(map(math.isfinite, (x, y, z))):
            return ['non-finite tool position']
        reasons = []
        if z < self.z_min:
            reasons.append(f'z={z:.3f} < z_min={self.z_min:.3f}')
        if self.xy_free_above is not None and z >= self.xy_free_above:
            return reasons
        if x < self.x_min:
            reasons.append(f'x={x:.3f} < x_min={self.x_min:.3f}')
        if x > self.x_max:
            reasons.append(f'x={x:.3f} > x_max={self.x_max:.3f}')
        if y < self.y_min:
            reasons.append(f'y={y:.3f} < y_min={self.y_min:.3f}')
        if y > self.y_max:
            reasons.append(f'y={y:.3f} > y_max={self.y_max:.3f}')
        if self.region is not None and not inside_convex(self.region, x, y, eps=1e-7):
            reasons.append(f'({x:.3f}, {y:.3f}) outside the table region')
        return reasons

    def is_safe(self, x: float, y: float, z: float) -> bool:
        return not self.violations(x, y, z)

    def check(self, x: float, y: float, z: float) -> Tuple[bool, str]:
        """(ok, message) - convenient for logging."""
        v = self.violations(x, y, z)
        return (not v), ('ok' if not v else '; '.join(v))

    def clamp(self, x: float, y: float, z: float) -> Tuple[float, float, float, bool]:
        """Nearest safe point to (x, y, z). Returns (x, y, z, was_clamped)."""
        cx = min(max(x, self.x_min), self.x_max)
        cy = min(max(y, self.y_min), self.y_max)
        if self.region is not None:
            cx, cy = nearest_in_convex(self.region, cx, cy)
            cx = min(max(cx, self.x_min), self.x_max)
            cy = min(max(cy, self.y_min), self.y_max)
        cz = max(z, self.z_min)
        return cx, cy, cz, (cx, cy, cz) != (x, y, z)

    # ------------------------------------------------------------------ ROS glue
    @classmethod
    def from_node(cls, node, prefix: str = 'safety.') -> 'WorkspaceLimits':
        """Declare ``safety.*`` parameters on an rclpy node and build limits from them."""
        values = {}
        for name, default in DEFAULT_LIMITS.items():
            full = prefix + name
            if not node.has_parameter(full):
                node.declare_parameter(full, default)
            values[name] = float(node.get_parameter(full).value)
        return cls(**values)


def check_path(limits: WorkspaceLimits,
               points: Iterable[Sequence[float]]) -> Tuple[bool, Optional[int], str]:
    """Check a sequence of (x, y, z) paddle points.

    Returns (ok, index_of_first_bad_point or None, reason).
    """
    for i, (x, y, z) in enumerate(points):
        v = limits.violations(x, y, z)
        if v:
            return False, i, '; '.join(v)
    return True, None, 'ok'
