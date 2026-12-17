"""Time scaling for the joint splines sent to the play controller."""

import math

import numpy as np


def _peak_ratio(controls, limits):
    """Bound a Bézier curve by the control points of its two halves."""
    ratios = controls / limits
    peak = 0.0
    while len(ratios) > 1:
        peak = max(peak, float(np.abs(ratios[[0, -1]]).max()))
        ratios = (ratios[:-1] + ratios[1:]) * 0.5
    return max(peak, float(np.abs(ratios).max()))


def joint_time_stretch(traj, limits, velocity_scaling, acceleration_scaling):
    """Multiplier for a validated MoveIt path, using joint-name keyed (v, a) limits.

    A time stretch divides velocity by the factor and acceleration by its square.
    Keep MoveIt's timing as a floor since its path can have other model constraints.
    Without model limits or a full derivative profile, conservatively scale the
    entire native plan as if it reached both full limits.
    """
    native_stretch = max(1 / velocity_scaling, 1 / math.sqrt(acceleration_scaling))
    points = traj.points
    size = len(traj.joint_names)
    stamps = [p.time_from_start.sec * 10**9 + p.time_from_start.nanosec for p in points]
    if (len(points) < 2 or stamps[0] != 0 or not all(n in limits for n in traj.joint_names)
            or any(len(p.velocities) != size for p in points)):
        return native_stretch

    dt = np.diff(stamps)[:, None] * 1e-9
    slope = np.diff([p.positions for p in points], axis=0) / dt
    velocity = np.asarray([p.velocities for p in points])
    v0, v1 = velocity[:-1], velocity[1:]
    if all(len(p.accelerations) == size for p in points):
        # Derivative control points of the controller's quintic Hermite spline.
        accel = np.asarray([p.accelerations for p in points])
        a0, a1 = accel[:-1] * dt / 4, accel[1:] * dt / 4
        v_controls = np.stack((v0, v0 + a0, 5*slope - 2*(v0 + v1) + a1 - a0,
                               v1 - a1, v1))
    elif all(len(p.accelerations) == 0 for p in points):
        # Positions and velocities alone select cubic interpolation.
        v_controls = np.stack((v0, 3*slope - v0 - v1, v1))
    else:
        return native_stretch
    a_controls = (len(v_controls) - 1) * np.diff(v_controls, axis=0) / dt
    vmax, amax = np.asarray([limits[n] for n in traj.joint_names]).T
    return max(1.0, _peak_ratio(v_controls, vmax * velocity_scaling),
               math.sqrt(_peak_ratio(a_controls, amax * acceleration_scaling)))
