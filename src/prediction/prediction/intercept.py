"""Decide where to block and whether a controlled strike can aim at the far goal."""

from collections import deque
from dataclasses import dataclass
from enum import IntEnum
import math

from prediction.puck_physics import covered_block_point


class Mode(IntEnum):
    HOLD = 0
    HOME = 1
    BLOCK = 2
    STRIKE = 3
    DRIVE = 4


@dataclass(frozen=True)
class Target:
    mode: Mode
    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    committed: bool = False
    confidence: float = 0.0


@dataclass(frozen=True)
class InterceptParams:
    length: float
    width: float
    goal_width: float
    line_x: float
    puck_radius: float
    paddle_radius: float
    commit_window: int = 3
    commit_tolerance: float = 0.012
    max_commit_std: float = 0.024
    hysteresis: float = 0.004
    strike_enabled: bool = False
    strike_travel: float = 0.025
    strike_lead: float = 0.35
    strike_max_speed: float = 0.2
    shot_speed: float = 0.50
    impact_restitution: float = 0.65
    # Sideways reach of BLOCK targets (m from the center line). 0 = just cover the goal
    # mouth (goal_width / 2 - paddle_radius). Larger = follow the puck across the table.
    block_half_width: float = 0.0
    # True: also follow shots that will miss the goal (demo), instead of going HOME.
    block_all_shots: bool = False
    # Largest shift from goal center while waiting for a shot (0 = stay centered).
    preposition_half_width: float = 0.0
    preposition_gain: float = 1.0
    move_time_gain: float = 4.1

    def __post_init__(self):
        values = tuple(float(v) for v in vars(self).values())
        if not all(map(math.isfinite, values)):
            raise ValueError('intercept parameters must be finite')
        if not (0 < self.goal_width <= self.width and
                0 < 2 * max(self.puck_radius, self.paddle_radius) < min(self.width, self.length)
                and min(self.puck_radius, self.paddle_radius) > 0):
            raise ValueError('set measured goal, table, puck and paddle sizes')
        if not 0 <= self.block_half_width <= self.width / 2 - self.paddle_radius:
            raise ValueError('block_half_width must keep the paddle on the table')
        if not 0 <= self.preposition_half_width <= min(self.goal_width / 2, self.width / 2 - self.paddle_radius):
            raise ValueError('the ready position must stay inside the goal mouth and table')
        if self.preposition_gain <= 0:
            raise ValueError('preposition_gain must be positive')
        if self.move_time_gain <= 0:
            raise ValueError('move_time_gain must be positive')
        if not (-self.length / 2 + self.paddle_radius <= self.line_x < 0):
            raise ValueError('the defense line must fit the paddle on the robot half')
        if (self.commit_window < 1 or
                min(self.commit_tolerance, self.max_commit_std, self.strike_travel,
                    self.strike_lead, self.strike_max_speed, self.shot_speed) <= 0 or
                self.hysteresis < 0 or not 0 <= self.impact_restitution <= 1):
            raise ValueError('invalid intercept timing, tolerance or strike settings')


def aim_strike(p: InterceptParams, y: float, vx: float, vy: float,
               confidence: float, speed_scaling: float = 1.0, *, line_x=None, box=None) -> Target | None:
    """Place the striker behind the puck along the modeled collision normal."""
    line_x = p.line_x if line_x is None else line_x
    dx, dy = p.length / 2 - line_x, -y
    distance = math.hypot(dx, dy)
    out_speed = max(p.shot_speed, math.hypot(vx, vy) * p.impact_restitution + 0.15)
    available = p.strike_max_speed * min(1.0, speed_scaling)
    for fraction in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4):
        # A slower shot can preserve the goal direction at the current pendant scaling.
        delta_x = fraction * out_speed * dx / distance - vx
        delta_y = fraction * out_speed * dy / distance - vy
        impulse = math.hypot(delta_x, delta_y)
        if impulse <= 0:
            continue
        nx, ny = delta_x / impulse, delta_y / impulse
        speed = vx * nx + vy * ny + impulse / (1 + p.impact_restitution)
        if not (nx > 0 and 0.018 <= speed <= available):
            continue
        gap = p.puck_radius + p.paddle_radius
        x, target_y = line_x - gap * nx, y - gap * ny
        if all(-p.length / 2 + p.paddle_radius <= x + offset * nx <= -p.paddle_radius and
               abs(target_y + offset * ny) <= p.width / 2 - p.paddle_radius and
               (box is None or box.contains(x + offset * nx, target_y + offset * ny))
               for offset in (-p.strike_travel, p.strike_travel)):
            return Target(Mode.STRIKE, x, target_y, speed * nx, speed * ny, True, confidence)
    return None


class InterceptPlanner:
    def __init__(self, params: InterceptParams, box=None):
        self.params = params
        self.box = box
        if box is not None and not (
                -params.length / 2 + params.paddle_radius <= box.x_min < box.x_max <= 0 and
                -params.width / 2 + params.paddle_radius <= box.y_min < box.y_max <= params.width / 2 - params.paddle_radius
                and box.contains(params.line_x, 0.0)):
            raise ValueError('play box must fit the striker on our half and contain the ready position')
        self._recent = deque(maxlen=params.commit_window)
        self._block_point = None
        self._strike = None

    def reset(self):
        self._recent.clear()
        self._block_point = None
        self._strike = None

    def update(self, *, valid: bool, will_cross: bool, y: float, std: float,
               vx: float, vy: float, remaining: float, arm_eta: float = 0.0,
               speed_scaling: float = 1.0, resting_puck: tuple | None = None,
               crossing_x=None, paddle_xy=None, goal_center_y=0.) -> Target:
        p = self.params
        box = self.box
        line_x = p.line_x if crossing_x is None or box is None else crossing_x
        if not valid or (will_cross and
                         (not all(map(math.isfinite, (y, std, vx, vy, remaining))) or
                          std < 0 or remaining <= 0 or not math.isfinite(line_x) or
                          (box is not None and not box.x_min - 1e-8 <= line_x <= box.x_max + 1e-8))):
            self.reset()
            return Target(Mode.HOLD)
        if not will_cross:
            self.reset()
            home_y = goal_center_y
            if resting_puck is not None:
                px, py = resting_puck
                if (box is not None and paddle_xy is not None and
                        -p.length / 2 <= px <= 0 and abs(py) <= p.width / 2 - p.puck_radius):
                    # Approach along the measured paddle-to-puck line. Stop at
                    # first contact; an already touching paddle holds position.
                    ax, ay = paddle_xy
                    distance = math.hypot(px - ax, py - ay)
                    gap = p.puck_radius + p.paddle_radius
                    fraction = 1 - gap / distance if distance > gap else 0.0
                    point = box.clamp(ax + fraction * (px - ax), ay + fraction * (py - ay))
                    return Target(Mode.HOME, *point, committed=True)
                if (0 < px <= p.length / 2 and abs(py) <= p.width / 2 - p.puck_radius):
                    # Intersect the puck-to-goal-center line with the defense line.
                    goal_x = -p.length / 2
                    aim_y = p.preposition_gain * (py-goal_center_y) * (p.line_x - goal_x) / (px - goal_x)
                    limit = p.preposition_half_width
                    if box is not None:
                        # Keep a centered puck within reach of the waiting face.
                        limit = min(limit, max(0.0, p.paddle_radius + p.puck_radius - p.hysteresis))
                    home_y += min(limit, max(-limit, aim_y))
            if box is not None:
                _, home_y = box.clamp(p.line_x, home_y)
            return Target(Mode.HOME, p.line_x, home_y, committed=True)

        # Shots that miss the mouth by more than the uncertainty need no block.
        if not p.block_all_shots and abs(y-goal_center_y) > p.goal_width / 2 + p.puck_radius + 2 * std:
            self.reset()
            home_y = box.clamp(p.line_x, goal_center_y)[1] if box else goal_center_y
            return Target(Mode.HOME, p.line_x, home_y, committed=True)

        if box is not None:
            line_x = min(box.x_max, max(box.x_min, line_x))
        self._recent.append((line_x, y))
        spread = max(math.dist(a, b) for a in self._recent for b in self._recent)
        stable = (len(self._recent) == p.commit_window and
                  spread <= p.commit_tolerance and std <= p.max_commit_std)
        confidence = 1.0 / (1.0 + std / p.max_commit_std)
        if self._strike is not None:
            contact, target = self._strike
            if (std <= p.max_commit_std and math.dist((line_x, y), contact) <= p.commit_tolerance and
                    math.hypot(target.vx, target.vy) <= p.strike_max_speed * speed_scaling):
                return target
            self._strike = None
        if p.strike_enabled and stable and remaining >= p.strike_lead + max(0.0, arm_eta):
            strike = aim_strike(p, y, vx, vy, confidence, speed_scaling, line_x=line_x, box=box)
            if strike is not None:
                self._strike = ((line_x, y), strike)
                return strike

        limit = (p.block_half_width or
                 max(0.0, min(p.goal_width, p.width) / 2 - p.paddle_radius))
        low, high = (box.y_min, box.y_max) if box is not None else (
            max(-p.width/2 + p.paddle_radius, goal_center_y-limit),
            min(p.width/2 - p.paddle_radius, goal_center_y+limit))
        point = (line_x, min(high, max(low, y)))
        if box is not None and paddle_xy is not None and 0 < speed_scaling <= 1:
            # Finish the current block while it covers the revised crossing.
            # For an uncovered shot, choose the closest block from the live wrist.
            def cover(paddle):
                return covered_block_point(line_x, y, std, paddle, box, p.paddle_radius, p.puck_radius, p.hysteresis)
            if self._block_point is not None and cover(self._block_point) == self._block_point:
                return Target(Mode.BLOCK, *self._block_point, committed=stable, confidence=confidence)
            point = cover(paddle_xy)
        if self._block_point is not None:
            old_x, old_y = self._block_point
            dx, dy = abs(point[0] - old_x), abs(point[1] - old_y)
            if math.hypot(dx, dy) < p.hysteresis:
                point = self._block_point
            elif dx < min(dy, p.hysteresis):
                point = (old_x, point[1])
            elif dy < p.hysteresis:
                point = (point[0], old_y)
        if box is not None:
            point = box.clamp(*point)
        self._block_point = point
        return Target(Mode.BLOCK, *self._block_point,
                      committed=stable, confidence=confidence)
