"""Puck motion on a level table. Positions and velocities use SI units."""

from dataclasses import dataclass, replace
from bisect import bisect_left, bisect_right
import math

import numpy as np


@dataclass(frozen=True)
class Table:
    length: float
    width: float
    puck_radius: float
    restitution: float = 1.0
    drag: float = 0.0

    def __post_init__(self):
        if not all(map(math.isfinite, (self.length, self.width, self.puck_radius,
                                       self.restitution, self.drag))):
            raise ValueError('table geometry and friction parameters must be finite')
        if not 0 < 2 * self.puck_radius < min(self.length, self.width):
            raise ValueError('set a measured puck radius and inner table dimensions')
        if not 0 <= self.restitution <= 1:
            raise ValueError('wall restitution must be between 0 and 1')
        if self.drag < 0:
            raise ValueError('linear drag must be nonnegative (1/s)')

    @property
    def side_wall(self):
        return self.width / 2 - self.puck_radius


@dataclass(frozen=True)
class State:
    x: float
    y: float
    vx: float
    vy: float

    def resting_position(self, time_since_detection, min_speed):
        if time_since_detection == 0.0 and math.hypot(self.vx, self.vy) < min_speed:
            return self.x, self.y
        return None


@dataclass(frozen=True)
class Crossing:
    y: float
    elapsed: float
    vx: float
    vy: float
    bounces: int
    path: tuple[tuple[float, float], ...]


def coast_time(dt, drag):
    """Distance traveled per unit starting velocity under linear drag."""
    return -math.expm1(-drag * dt) / drag if drag else dt


def propagate(state: State, dt: float, table: Table, max_bounces: int = 32):
    """Return the state, wall count and polyline, or None beyond the bounce budget."""
    if not all(map(math.isfinite, (state.x, state.y, state.vx, state.vy, dt))) or dt < 0:
        return None
    wall = table.side_wall
    if abs(state.y) > wall + 0.01 or abs(state.x) > table.length / 2 + 0.01:
        return None

    x, y, vx, vy = state.x, min(wall, max(-wall, state.y)), state.vx, state.vy
    path = [(x, y)]
    # In coast-time coordinates each free segment is linear. Wall restitution
    # and isotropic drag commute, so decay the exit velocity just once.
    remaining = coast_time(dt, table.drag)
    bounces = 0
    while remaining > 0 and vy:
        boundary = math.copysign(wall, vy)
        wall_time = max(0.0, (boundary - y) / vy)
        if wall_time > remaining:
            break
        if bounces >= max_bounces:
            return None
        x += vx * wall_time
        y = boundary
        path.append((x, y))
        remaining -= wall_time
        vy *= -table.restitution
        bounces += 1

    decay = math.exp(-table.drag * dt)
    result = State(x + vx * remaining, y + vy * remaining, vx * decay, vy * decay)
    if not all(map(math.isfinite, (result.x, result.y, result.vx, result.vy))):
        return None
    if path[-1] != (result.x, result.y):
        path.append((result.x, result.y))
    return result, bounces, tuple(path)


def predict_crossing(state: State, line_x: float, table: Table, max_bounces: int = 2,
                     min_speed: float = 0.05, horizon: float = 2.5) -> Crossing | None:
    if not -table.length / 2 < line_x < table.length / 2:
        raise ValueError('defense line must lie within the playing surface')
    if not (state.x > line_x and state.vx <= -min_speed < 0):
        return None
    coast = (line_x - state.x) / state.vx
    if not 0 < coast <= coast_time(horizon, table.drag):
        return None
    decay_loss = table.drag * coast
    if decay_loss >= 1:
        return None
    elapsed = -math.log1p(-decay_loss) / table.drag if table.drag else coast
    if not 0 < elapsed <= horizon:
        return None
    motion = propagate(state, elapsed, table, max_bounces)
    if motion is None:
        return None
    end, bounces, path = motion
    return Crossing(end.y, elapsed, end.vx, end.vy, bounces, path)


class ShotPath:
    """One piecewise flight per observation, shared by goal and box crossings."""
    def __init__(self, state, table, max_bounces, min_speed, horizon):
        self.state, self.table = state, table
        self.times, self.points, self.speeds = [], [], []
        self.limit = coast_time(horizon, table.drag)
        self.truncated = False
        if (not all(map(math.isfinite, (state.x, state.y, state.vx, state.vy))) or
                not state.vx <= -min_speed < 0 or abs(state.x) > table.length / 2 + .01 or
                abs(state.y) > table.side_wall + .01):
            return
        t = 0.
        y = max(-table.side_wall, min(table.side_wall, state.y))
        vy = state.vy
        for bounce in range(max_bounces + 1):
            self.times.append(t)
            self.points.append((state.x + t * state.vx, y))
            self.speeds.append(vy)
            if not vy:
                break
            wall = math.copysign(table.side_wall, vy)
            t += (wall - y) / vy
            if t > self.limit:
                break
            if bounce == max_bounces:
                self.truncated, self.limit = True, t
                break
            vy, y = -table.restitution * vy, wall

    def crossing(self, depth):
        if not self.times:
            return None
        u = (depth - self.state.x) / self.state.vx
        if not 0 < u <= self.limit or (self.truncated and u >= self.limit):
            return None
        i = bisect_right(self.times, u) - 1
        _, y0 = self.points[i]
        vy = self.speeds[i]
        y = y0 + vy * (u - self.times[i])
        drag = self.table.drag
        if drag * u >= 1:
            return None
        elapsed = -math.log1p(-drag * u) / drag if drag else u
        points = self.points[:i+1]
        if points[-1] != (depth, y):
            points.append((depth, y))
        decay = 1 - drag * u
        return Crossing(y, elapsed, self.state.vx * decay, vy * decay, i, tuple(points))

    def closest_depths(self, box, paddle):
        """Include the closest point on each incoming segment, including after a rail."""
        px, py = paddle
        for i, (x, y) in enumerate(self.points):
            end = self.times[i + 1] if i + 1 < len(self.times) else self.limit
            low = max(box.x_min, self.state.x + self.state.vx * end)
            high = min(box.x_max, x)
            if low <= high:
                slope = self.speeds[i] / self.state.vx
                closest = x + ((px - x) + slope * (py - y)) / (1 + slope**2)
                yield min(high, max(low, closest))


def box_travel_time(distance, scale, move_time_gain):
    """Estimate dispatch plus acceleration-limited travel using the station's 75% calibration."""
    return 0.025 + move_time_gain * math.sqrt(distance) * 0.75 / scale


class CheckedTravelTimes:
    """Interpolate nominal time versus sqrt(distance) on adjacent sampled rays."""
    def __init__(self, origin, samples):
        self.origin = origin
        self.rays = [[] for _ in range(8)]
        for x, y, duration in samples:
            dx, dy = x - origin[0], y - origin[1]
            if not all(map(math.isfinite, (dx, dy, duration))) or duration <= 0:
                raise ValueError('invalid checked motion sample')
            angle = math.atan2(dy, dx) * 4 / math.pi
            if abs(angle - round(angle)) > 1e-5 or math.hypot(dx, dy) <= .005:
                raise ValueError('invalid motion sample direction or distance')
            self.rays[round(angle) % 8].append((math.sqrt(math.hypot(dx, dy)), duration))
        for ray in self.rays:
            ray.sort()

    def estimate(self, paddle, target, scale, *, dispatch=0.025):
        if math.dist(paddle, self.origin) > .005 or not 0 < scale <= 1:
            return None
        dx, dy = target[0] - paddle[0], target[1] - paddle[1]
        distance = math.sqrt(math.hypot(dx, dy))
        angle = (math.atan2(dy, dx) * 4 / math.pi) % 8
        if abs(angle - round(angle)) < 1e-6:
            angle = float(round(angle))
        nominal = 0.0
        for direction in range(math.floor(angle), math.ceil(angle) + 1):
            ray = self.rays[direction % 8]
            i = bisect_left(ray, (distance,))
            if i == len(ray):
                return None
            lo, a = ray[i - 1] if i else (0., 0.)
            hi, b = ray[i]
            nominal += (1 - abs(angle - direction)) * (a + (b - a) * (distance - lo) / (hi - lo))
        return dispatch + nominal / scale


def covered_block_point(x, y, std, paddle, box, paddle_radius, puck_radius, hysteresis):
    """Closest box point covering the crossing, reserving forecast and hysteresis margins."""
    radius = max(0.0, min(paddle_radius, paddle_radius + puck_radius - std) - hysteresis)
    center = (x, y)
    if box.contains(*paddle) and math.dist(paddle, center) <= radius:
        return paddle
    distance = math.dist(paddle, center)
    if distance > radius:
        radial = tuple(c + (v - c) * radius / distance for c, v in zip(center, paddle))
        if box.contains(*radial):
            return radial

    # On each polygon edge, intersect the edge segment with the coverage disk.
    corners = box.corners()
    candidates = []
    nearest = None
    best_error = math.inf
    for a, b in zip(corners, corners[1:] + corners[:1]):
        dx, dy = b[0]-a[0], b[1]-a[1]
        length = math.hypot(dx, dy)
        ux, uy = dx/length, dy/length
        along = (x-a[0])*ux + (y-a[1])*uy
        offset = (x-a[0])*uy - (y-a[1])*ux
        t = min(length, max(0., along))
        point = (a[0]+t*ux, a[1]+t*uy)
        error = math.dist(point, center)
        if error < best_error:
            best_error, nearest = error, point
        if abs(offset) <= radius:
            reach = math.sqrt(max(0., radius**2-offset**2))
            low, high = max(0., along-reach), min(length, along+reach)
            if low <= high:
                t = min(high, max(low, (paddle[0]-a[0])*ux + (paddle[1]-a[1])*uy))
                candidates.append((a[0]+t*ux, a[1]+t*uy))
    if candidates:
        return box.clamp(*min(candidates, key=lambda point: math.dist(point, paddle)))
    return box.clamp(*center) if box.contains(*center) else box.clamp(*nearest)


def choose_box_crossing(state, table, box, paddle, scale, age, line_x, paddle_radius,
                        move_time_gain, max_bounces, min_speed, horizon, *,
                        covariance=None, restitution_std=0.0, hysteresis=0.004, travel_times=None,
                        forecast=None, flight=None):
    """Pick a puck crossing in the measured rectangle using estimated arm travel time."""
    if state.vx > -min_speed or state.x <= box.x_min:
        return None
    px = paddle[0]
    if forecast is None:
        forecast = CrossingForecast(state, table, covariance, restitution_std)
    # Include the wrist's present depth, the crease and both ends of the box.
    depths = {min(box.x_max, max(box.x_min, px)), line_x}
    depths.update(box.x_min + (box.x_max - box.x_min) * i / 8 for i in range(9))
    if flight is None:
        flight = ShotPath(state, table, max_bounces, min_speed, horizon)
    depths.update(flight.closest_depths(box, paddle))
    best, best_score = None, None
    for depth in sorted(depths):
        crossing = flight.crossing(depth)
        if crossing is None or crossing.elapsed <= age:
            continue
        std = forecast.lateral_std(crossing)
        target = covered_block_point(depth, crossing.y, std, paddle, box, paddle_radius, table.puck_radius, hysteresis)
        distance = math.dist(target, paddle)
        # The checked paths in both station bags were acceleration limited. This
        # estimates time to position; the actual controller still retimes every path.
        travel = travel_times.estimate(paddle, target, scale) if travel_times is not None else None
        if travel is None:
            travel = box_travel_time(distance, scale, move_time_gain)
        miss = max(0.0, math.dist(target, (depth, crossing.y)) - paddle_radius - table.puck_radius)
        earliest = max(0.0, crossing.elapsed - forecast.arrival_std(crossing))
        late = max(0.0, age + travel - earliest)
        score = (miss, late, distance, crossing.elapsed)
        if best_score is None or score < best_score:
            best, best_score = crossing, score
    return best


class CrossingForecast:
    """Project the observation covariance once for all depths in this camera frame."""
    def __init__(self, state, table, covariance, restitution_std=0.0):
        self.state = state
        self.table = table
        self.variance = None
        self.x_variance = None
        self.rail_models = ()
        if covariance is None or state.vx == 0 or not 0 <= restitution_std < math.inf:
            return
        cov = np.asarray(covariance, dtype=float)
        if cov.size != 16 or not np.isfinite(cov).all():
            return
        cov = cov.reshape(4, 4)
        if not np.allclose(cov, cov.T, rtol=1e-6, atol=1e-10) or np.min(np.linalg.eigvalsh(cov)) < -1e-10:
            return
        axis = np.array([-state.vy / state.vx, 1.0])
        self.variance = (float(axis @ cov[:2, :2] @ axis), 2 * float(axis @ cov[:2, 2:] @ axis),
                         float(axis @ cov[2:, 2:] @ axis))
        self.x_variance = (cov[0, 0], 2 * cov[0, 2], cov[2, 2])
        if table and restitution_std:
            self.rail_models = tuple(replace(table, restitution=e) for e in
                                     (max(0., table.restitution - restitution_std),
                                      min(1., table.restitution + restitution_std)) if e != table.restitution)

    def arrival_std(self, crossing):
        """Time spread at a fixed depth from longitudinal state uncertainty."""
        if self.x_variance is None:
            return 0.0  # callers without covariance use the nominal deadline
        coast = coast_time(crossing.elapsed, self.table.drag) if self.table else crossing.elapsed
        a, b, c = self.x_variance
        return math.sqrt(max(0., a + coast * (b + coast * c))) / abs(crossing.vx)

    def lateral_std(self, crossing):
        if self.variance is None:
            return math.inf
        coast = coast_time(crossing.elapsed, self.table.drag) if self.table else crossing.elapsed
        a, b, c = self.variance
        variance = a + coast * (b + coast * c)
        if not math.isfinite(variance):
            return math.inf
        spread = 0.0
        if crossing.bounces:
            for model in self.rail_models:
                alternate = propagate(self.state, crossing.elapsed, model)
                if alternate is None:
                    return math.inf
                spread = max(spread, abs(alternate[0].y - crossing.y))
        return math.sqrt(max(0., variance) + spread**2)


def crossing_uncertainty(state: State, crossing: Crossing, covariance,
                         table: Table | None = None, restitution_std: float = 0.0) -> float:
    return CrossingForecast(state, table, covariance, restitution_std).lateral_std(crossing)
