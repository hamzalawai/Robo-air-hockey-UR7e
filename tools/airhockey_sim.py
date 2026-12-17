"""Offline-only closed loop using the production puck model, Kalman filter and planner."""

from collections import deque
from dataclasses import dataclass, replace
import math
from pathlib import Path

import numpy as np
import yaml

from prediction.intercept import InterceptParams, InterceptPlanner, Mode, Target
from prediction.puck_physics import State, Table, coast_time, crossing_uncertainty, predict_crossing, propagate
from vision.kalman import PuckKalmanFilter


DT = 1 / 60
CONFIG = Path(__file__).resolve().parents[1] / 'src/airhockey_bringup/config'


def settings():
    table = yaml.safe_load((CONFIG / 'demo_table.yaml').read_text())['/**']['ros__parameters']
    vision = yaml.safe_load((CONFIG / 'vision.yaml').read_text())['puck_tracker_node']['ros__parameters']
    config = yaml.safe_load((CONFIG / 'prediction.yaml').read_text())
    shared = config.get('/**', {}).get('ros__parameters', {})
    predictor = {**shared, **config['trajectory_predictor_node']['ros__parameters']}
    planner = {**shared, **config['intercept_planner_node']['ros__parameters']}
    model = Table(table['table_length'], table['table_width'], table['puck_radius'],
                  predictor['wall_restitution'], predictor.get('linear_drag', 0.0))
    params = InterceptParams(model.length, model.width, table['goal_width'], table['defense_line_x'],
                             model.puck_radius, table['paddle_radius'],
                             strike_travel=table['strike_travel'],
                             **{k: v for k, v in planner.items()
                                if k in InterceptParams.__dataclass_fields__})
    return model, params, vision, predictor


@dataclass(frozen=True)
class Scenario:
    puck: State
    table: Table
    delay_frames: int = 2
    measurement_noise: float = .0015
    dropout: float = .03


def make_scenario(rng, table, params, bank=False, randomized=False):
    actual = (replace(table, restitution=float(rng.uniform(.65, .98)),
                      drag=float(rng.uniform(0, .7))) if randomized else table)
    x, speed = float(rng.uniform(.13, .26)), float(rng.uniform(.28, 1.25))
    y = float(rng.uniform(-.10, .10))
    crossing_y = float(rng.uniform(-params.goal_width*.43, params.goal_width*.43))
    if bank:
        wall = actual.side_wall * rng.choice([-1, 1])
        crossing_y = wall + (wall - crossing_y) / max(.1, actual.restitution)
    vy = (crossing_y - y) * speed / (x - params.line_x)
    puck = State(x, y, -speed, vy)
    if not randomized:
        return Scenario(puck, actual)
    return Scenario(puck, actual, int(rng.integers(0, 6)), float(rng.uniform(.0005, .004)),
                    float(rng.uniform(0, .15)))


def disk_contact(start, end, radius):
    """First intersection fraction for a relative linear sweep of two disks."""
    delta = end - start
    a = float(delta @ delta)
    b = float(start @ delta)
    c = float(start @ start) - radius**2
    if a <= 0 or b >= 0:
        return None
    if c <= 0:
        return 0.0
    discriminant = b*b - a*c
    if discriminant < 0:
        return None
    u = c / (-b + math.sqrt(discriminant))
    return u if 0 <= u <= 1 else None


class Game:
    def __init__(self, rng, scenario, model, params, vision, predictor, strike=True):
        self.rng, self.scenario, self.model = rng, scenario, model
        self.params = replace(params, strike_enabled=strike)
        self.planner = InterceptPlanner(self.params)
        self.filter = PuckKalmanFilter(vision['process_noise'], vision['measurement_noise'],
                                       vision['lost_timeout'], vision['acquire_samples'],
                                       model.restitution, model.drag, vision.get('wall_restitution_std', 0.0))
        self.predictor = predictor
        self.puck = scenario.puck
        self.paddle = np.array([params.line_x, 0.0])
        self.velocity = np.zeros(2)
        r = params.paddle_radius
        self.low = np.array([-model.length/2+r, -model.width/2+r])
        self.high = np.array([-r, model.width/2-r])
        self.time, self.frames = 0.0, 0
        self.queue = deque()
        self.target = Target(Mode.HOLD)
        self.crossing = self.first_prediction = None
        self.predictions = []
        self.deadline = None
        self.contacts = 0
        self.outcome = None

    def observe(self):
        sample = None
        if self.rng.random() >= self.scenario.dropout:
            sample = np.array([self.puck.x, self.puck.y]) + self.rng.normal(
                0, self.scenario.measurement_noise, size=2)
            sample[1] = np.clip(sample[1], -self.model.side_wall, self.model.side_wall)
        self.queue.append((self.time, sample))
        if len(self.queue) <= self.scenario.delay_frames:
            return
        stamp, sample = self.queue.popleft()
        self.filter.update(stamp, [] if sample is None else [sample], self.model.side_wall)
        valid = (self.filter.status == self.filter.TRACKING and
                 self.time - stamp <= self.predictor['max_capture_age'] and
                 self.filter.time_since_detection <= self.predictor['max_detection_gap'])
        self.crossing = None
        resting_puck = None
        std = elapsed = 0.0
        if valid:
            state = State(*self.filter.state)
            self.crossing = predict_crossing(state, self.params.line_x, self.model,
                                              self.predictor['max_bounces'],
                                              self.predictor['min_speed'], self.predictor['horizon'])
            if self.crossing is not None:
                elapsed = stamp + self.crossing.elapsed - self.predictor['extra_latency'] - self.time
                std = crossing_uncertainty(state, self.crossing, self.filter.covariance,
                                           self.model, self.predictor.get('wall_restitution_std', 0.0))
                if elapsed > 0 and math.isfinite(std) and not self.contacts:
                    sample = (self.time, self.crossing.y, self.time + elapsed, std)
                    self.predictions.append(sample)
                    if self.first_prediction is None:
                        self.first_prediction = sample
            else:
                resting_puck = state.resting_position(self.filter.time_since_detection,
                                                      self.predictor['min_speed'])
        cross = self.crossing
        self.deadline = self.time + elapsed if cross else None
        self.target = self.planner.update(valid=valid, will_cross=cross is not None,
                                          y=cross.y if cross else 0, std=std,
                                          vx=cross.vx if cross else 0, vy=cross.vy if cross else 0,
                                          remaining=elapsed, resting_puck=resting_puck)

    def desired_paddle(self):
        target = self.target
        point = np.array([target.x, target.y])
        if target.mode == Mode.STRIKE:
            velocity = np.array([target.vx, target.vy])
            travel = self.params.strike_travel
            direction = velocity / np.linalg.norm(velocity)
            if self.deadline is not None and self.deadline - self.time <= travel / np.linalg.norm(velocity):
                point += direction * travel
            else:
                point -= direction * travel
        return self.paddle if target.mode == Mode.HOLD else point

    def physics_step(self, desired, dt):
        old_paddle = self.paddle.copy()
        delta = desired - old_paddle
        distance = np.linalg.norm(delta)
        stop_speed = min(.20, math.sqrt(2 * 1.5 * distance))
        desired_velocity = delta * (stop_speed / distance) if distance > 1e-9 else np.zeros(2)
        dv = desired_velocity - self.velocity
        self.velocity += dv * min(1, 1.5 * dt / max(1e-9, np.linalg.norm(dv)))
        self.paddle = np.clip(old_paddle + self.velocity * dt, self.low, self.high)
        self.velocity = (self.paddle - old_paddle) / dt
        old = self.puck
        table = self.scenario.table
        end, _, _ = propagate(old, dt, table)
        gap = table.puck_radius + self.params.paddle_radius
        fraction = disk_contact(np.array([old.x, old.y]) - old_paddle,
                                np.array([end.x, end.y]) - self.paddle, gap)
        if fraction is not None:
            at, _, _ = propagate(old, dt * fraction, table)
            center = old_paddle + fraction * (self.paddle - old_paddle)
            normal = np.array([at.x, at.y]) - center
            if np.linalg.norm(normal) > 1e-9:
                normal /= np.linalg.norm(normal)
                velocity = np.array([at.vx, at.vy])
                inward = float((velocity - self.velocity) @ normal)
                if inward < 0:
                    velocity -= (1 + self.params.impact_restitution) * inward * normal
                    point = center + (gap + 1e-6) * normal
                    impact = State(point[0], float(np.clip(point[1], -table.side_wall, table.side_wall)),
                                   *velocity)
                    end, _, _ = propagate(impact, dt * (1 - fraction), table)
                    self.contacts += 1
        end_wall = table.length / 2 - table.puck_radius
        if abs(end.x) >= end_wall:
            boundary = math.copysign(end_wall, end.x)
            if abs(end.y) <= self.params.goal_width / 2 - table.puck_radius:
                self.outcome = 'scored' if boundary > 0 else 'conceded'
            else:
                end = replace(end, x=boundary - (end.x - boundary) * table.restitution,
                              vx=-table.restitution * end.vx)
        self.puck = end

    def step(self, desired=None):
        if self.outcome is not None:
            return
        if desired is not None:
            desired = np.asarray(desired, dtype=float)
            if desired.shape != (2,) or not np.isfinite(desired).all():
                raise ValueError('paddle target must contain two finite coordinates')
        self.observe()
        target = self.desired_paddle() if desired is None else desired
        target = np.clip(target, self.low, self.high)
        for _ in range(3):
            self.physics_step(target, DT / 3)
            if self.outcome:
                break
        self.frames += 1
        self.time = self.frames * DT
        if self.time >= 4 and self.outcome is None:
            self.outcome = 'timeout'
