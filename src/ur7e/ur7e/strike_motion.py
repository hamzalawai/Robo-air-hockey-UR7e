"""Measure contact timing and speed on a checked Cartesian strike trajectory."""

import math


def follow_through_distance(contact, direction, runup, travel, inside):
    """Move the braking point past contact when the checked box has room."""
    x, y = contact[:2]
    dx, dy = direction
    preferred = min(runup, 2 * travel)
    if preferred > travel and inside(x + preferred*dx, y + preferred*dy):
        return preferred
    return travel


def ramp_into_contact(traj, samples, contact):
    """Ease into a checked stroke, removing the extra time stretch by impact.

    Integrate dt_new/dt = 1 + k*(1+cos(pi*t/contact))/2 before
    impact. Transform the joint derivatives with the same clock. Past contact
    the original braking profile runs at its checked rate.
    """
    k = .4
    for pt, (t, _) in zip(traj.points, samples):
        phase = math.pi * min(t / contact, 1.)
        rate = 1 + .5*k*(1 + math.cos(phase))
        slope = -.5*k*math.pi/contact * math.sin(phase)
        seconds = t + .5*k*(min(t, contact) + contact/math.pi*math.sin(phase))
        vel = pt.velocities
        pt.accelerations = [a/rate**2 - v*slope/rate**3 for a, v in zip(pt.accelerations, vel)]
        pt.velocities = [v/rate for v in vel]
        pt.time_from_start.sec, pt.time_from_start.nanosec = divmod(round(seconds*1e9), 10**9)
    return [(pt.time_from_start.sec + pt.time_from_start.nanosec*1e-9, xyz)
            for pt, (_, xyz) in zip(traj.points, samples)]


def on_strike_line(position, contact, direction, max_error=0.002):
    """Can a straight forward path from this wrist pose pass through contact?"""
    x, y = contact[0] - position[0], contact[1] - position[1]
    dx, dy = direction
    return x * dx + y * dy > max_error and abs(x * dy - y * dx) <= max_error


def peak_cartesian_speed(samples):
    if len(samples) < 2:
        return None
    speeds = []
    for (a_time, a), (b_time, b) in zip(samples, samples[1:]):
        dt = b_time - a_time
        if not math.isfinite(dt) or dt <= 0:
            return None
        speed = math.dist(a, b) / dt
        if not math.isfinite(speed):
            return None
        speeds.append(speed)
    return max(speeds)


def contact_timing(samples, contact, direction, max_line_error=0.004):
    """Return (trajectory seconds to contact, m/s near contact, peak sampled m/s)."""
    dx, dy = direction
    previous = None
    crossing = None
    peak_speed = peak_cartesian_speed(samples)
    if peak_speed is None:
        return None
    for t, (x, y, _) in samples:
        offset = ((x - contact[0]) * dx + (y - contact[1]) * dy)
        cross_track_error = abs((x - contact[0]) * dy - (y - contact[1]) * dx)
        if not all(map(math.isfinite, (t, offset, cross_track_error))) or cross_track_error > max_line_error:
            return None
        if previous is not None:
            prev_time, prev_offset = previous
            if t <= prev_time or offset < prev_offset - 0.001:
                return None
            speed = (offset - prev_offset) / (t - prev_time)
            if crossing is None and prev_offset < 0 <= offset and speed > 0:
                crossing = (prev_time - prev_offset / speed, speed)
        elif offset >= -0.001:
            return None
        previous = (t, offset)
    if crossing is None or previous[1] <= 0.001:
        return None
    return crossing[0], crossing[1], peak_speed
