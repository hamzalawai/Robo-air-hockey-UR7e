"""Timestamped constant-velocity filter with side-wall reflection and dropout handling."""

import math

import numpy as np


class PuckKalmanFilter:
    LOST = 0
    ACQUIRING = 1
    TRACKING = 2

    def __init__(self, process_noise, measurement_noise, lost_timeout=0.20,
                 acquire_samples=3, bounce_restitution=1.0, linear_drag=0.0,
                 restitution_std=0.0):
        if (not all(math.isfinite(v) and v > 0
                    for v in (process_noise, measurement_noise, lost_timeout)) or
                acquire_samples < 2 or not 0 <= bounce_restitution <= 1 or
                not all(math.isfinite(v) and v >= 0 for v in (linear_drag, restitution_std))):
            raise ValueError('invalid puck filter noise, timeout, or bounce settings')
        self.process_noise = process_noise
        self.measurement_var = measurement_noise**2
        self.lost_timeout = lost_timeout
        self.acquire_samples = acquire_samples
        self.bounce_restitution = bounce_restitution
        self.linear_drag = linear_drag
        self.restitution_std = restitution_std
        self.reset()

    def reset(self):
        self.state = np.zeros(4)
        self.covariance = np.zeros((4, 4))
        self.last_stamp = None
        self.last_detection = None
        self.last_measurement = None
        self.hits = 0

    @property
    def status(self):
        if self.last_detection is None:
            return self.LOST
        return self.TRACKING if self.hits >= self.acquire_samples else self.ACQUIRING

    @property
    def time_since_detection(self):
        return (self.last_stamp - self.last_detection if self.last_detection is not None
                else math.inf)

    def predict(self, dt, side_wall):
        coast = -math.expm1(-self.linear_drag * dt) / self.linear_drag if self.linear_drag else dt
        decay = math.exp(-self.linear_drag * dt)
        transition = np.array([[1, 0, coast, 0], [0, 1, 0, coast],
                               [0, 0, decay, 0], [0, 0, 0, decay]])
        accel = np.array([[dt**2 / 2, 0], [0, dt**2 / 2], [dt, 0], [0, dt]])
        self.state = transition @ self.state
        self.covariance = (transition @ self.covariance @ transition.T +
                           self.process_noise**2 * (accel @ accel.T))
        # At most one rail contact is plausible in one short filter interval. If
        # the model diverged farther, let the next measurements reacquire it.
        y = self.state[1]
        if abs(y) > 3 * side_wall:
            self.reset()
        elif abs(y) > side_wall:
            boundary = math.copysign(side_wall, y)
            excess, incoming = y - boundary, self.state[3]
            self.state[1] = boundary - excess * self.bounce_restitution
            self.state[3] = -incoming * self.bounce_restitution
            reflect = np.diag([1.0, -self.bounce_restitution, 1.0, -self.bounce_restitution])
            self.covariance = reflect @ self.covariance @ reflect
            impact = np.array([0.0, excess, 0.0, incoming])
            self.covariance += self.restitution_std**2 * np.outer(impact, impact)
            self.covariance[3, 3] += self.process_noise**2 * dt**2

    def update(self, stamp, observations, side_wall):
        """Return the index of the associated measurement, or None for a missed frame."""
        if not (math.isfinite(stamp) and math.isfinite(side_wall) and side_wall > 0):
            return None
        if self.last_stamp is not None and stamp <= self.last_stamp:
            if self.last_stamp - stamp < self.lost_timeout:
                return None
            self.reset()
        if self.last_detection is not None and stamp - self.last_detection >= self.lost_timeout:
            self.reset()
        if self.last_stamp is not None and self.last_detection is not None:
            self.predict(stamp - self.last_stamp, side_wall)
        self.last_stamp = stamp
        candidates = [(i, xy) for i, xy in enumerate(observations)
                      if len(xy) == 2 and all(map(math.isfinite, xy)) and abs(xy[1]) <= side_wall]
        if not candidates:
            return None
        indices, observations = zip(*candidates)
        if self.last_detection is None:
            self.state[:2] = observations[0]
            self.covariance = np.diag([self.measurement_var, self.measurement_var, 4.0, 4.0])
            self.last_detection = stamp
            self.last_measurement = np.array(observations[0], dtype=float)
            self.hits = 1
            return indices[0]

        measurement = self.measurement_var * np.eye(2)
        s = self.covariance[:2, :2] + measurement
        residuals = np.asarray(observations) - self.state[:2]
        normalized = np.linalg.solve(s, residuals.T).T
        distances = np.sum(residuals * normalized, axis=1)
        index = int(np.argmin(distances))
        if distances[index] > 16.0:
            # Far from the prediction: the puck was hit (a sudden velocity change the
            # constant-velocity model can't follow). Restart at the measurement, with the
            # velocity from the last two sightings, instead of discarding real detections
            # until the lost timeout.
            observed = np.array(observations[index], dtype=float)
            dt = stamp - self.last_detection
            velocity = (observed - self.last_measurement) / dt
            velocity_var = max(2 * self.measurement_var / dt**2, 0.25)
            self.state = np.concatenate([observed, velocity])
            self.covariance = np.diag([self.measurement_var, self.measurement_var,
                                       velocity_var, velocity_var])
            self.last_detection = stamp
            self.last_measurement = observed
            self.hits = min(self.hits, self.acquire_samples - 1)
            return indices[index]
        gain = np.linalg.solve(s, self.covariance[:2, :]).T
        self.state += gain @ residuals[index]
        residual_map = np.eye(4)
        residual_map[:, :2] -= gain
        self.covariance = (residual_map @ self.covariance @ residual_map.T +
                           gain @ measurement @ gain.T)
        self.last_detection = stamp
        self.last_measurement = np.array(observations[index], dtype=float)
        self.hits += 1
        return indices[index]
