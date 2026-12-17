"""Compare observed puck crossings, actual paddle positions and block timing in a defense bag."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
import yaml

from bag_io import read_messages, stamp_ns


def observed_crossings(frames, line):
    """Interpolate two consecutive positive detections and trace the continuous incoming run."""
    for i in range(1, len(frames)):
        t0, p = frames[i - 1]
        t1, q = frames[i]
        if p is None or q is None or not 0 < t1 - t0 <= 80_000_000:
            continue
        if not p[0] > line >= q[0] or (p[0] - q[0]) / ((t1 - t0) * 1e-9) <= .05:
            continue
        fraction = (line - p[0]) / (q[0] - p[0])
        start = i - 1
        while start > 0:
            prev_t, prev = frames[start - 1]
            curr_t, curr = frames[start]
            if (prev is None or not 0 < curr_t - prev_t <= 80_000_000 or
                    prev[0] < curr[0] - .002 or t1 - prev_t > 2_500_000_000):
                break
            start -= 1
        yield frames[start][0], t0 + round(fraction * (t1 - t0)), p[1] + fraction * (q[1] - p[1])


def summary(values):
    if not values:
        return 'no samples'
    median, p95 = np.percentile(values, [50, 95])
    return f'n={len(values)}, median={median:.1f}, p95={p95:.1f}'


def report_forecast_leads(raw, line, forecasts):
    """Score the most recent forecast actually available before each raw puck crossing."""
    received = [entry[0] for entry in forecasts]
    crossings = list(observed_crossings(raw, line))
    for lead_ms in (500, 300, 150):
        lateral, timing = [], []
        eligible = 0
        for start, crossing, y in crossings:
            cutoff = crossing - lead_ms * 1_000_000
            if cutoff < start:
                continue
            eligible += 1
            i = bisect_right(received, cutoff) - 1
            if i < 0:
                continue
            _, source, estimate = forecasts[i]
            if estimate is None or not max(start, cutoff - 100_000_000) <= source <= cutoff:
                continue
            t_forecast, y_forecast = estimate
            lateral.append(1000 * abs(y_forecast - y))
            timing.append(abs(t_forecast - crossing) / 1e6)
        print(f'{lead_ms} ms lead, forecast for {len(lateral)}/{eligible} observable approaches. '
              f'Lateral error in mm: {summary(lateral)}. Arrival error in ms: {summary(timing)}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag')
    parser.add_argument('--table', type=Path, default=Path('src/airhockey_bringup/config/table.yaml'))
    args = parser.parse_args()
    table = yaml.safe_load(args.table.read_text())['/**']['ros__parameters']
    line = table['defense_line_x']
    contact = table['paddle_radius'] + table['puck_radius']
    raw, arm, targets, events, forecasts = [], [], defaultdict(list), [], []
    topics = ['/vision/puck_detection', '/ur7e/arm_status', '/prediction/paddle_target', '/airhockey/timing',
              '/prediction/goal_crossing']
    for topic, msg, received in read_messages(args.bag, topics):
        if topic == topics[3]:
            events.append(json.loads(msg.data))
            continue
        if msg.header.frame_id != 'table':
            continue
        stamp = stamp_ns(msg.header.stamp)
        if topic == topics[0]:
            raw.append((stamp, (msg.x, msg.y) if msg.detected else None))
        elif topic == topics[1]:
            pos = (msg.paddle_x, msg.paddle_y)
            ready = msg.state in (msg.STATE_IDLE, msg.STATE_MOVING, msg.STATE_AT_TARGET)
            arm.append((stamp, pos if ready and all(map(math.isfinite, pos)) else None))
        elif topic == topics[4]:
            estimate = ((stamp_ns(msg.t_cross), msg.y_cross) if msg.tracking_valid and msg.will_cross
                        and math.isfinite(msg.y_cross) else None)
            forecasts.append((received, stamp, estimate))
        else:
            targets[stamp].append((msg.mode, msg.y, stamp_ns(msg.deadline), received))
    arm.sort(key=lambda a: a[0])
    if not arm:
        parser.exit(1, 'No table-frame /ur7e/arm_status samples in the bag. Check whether the play controller started.\n')
    times = [row[0] for row in arm]
    frames = sorted((s, p) for s, p in raw if times[0] <= s <= times[-1])
    print(f'Arm feedback span {(times[-1]-times[0])*1e-9:.1f} s. '
          f'Accepted detections {sum(p is not None for _, p in frames)}/{len(frames)} frames.')
    if forecasts:
        report_forecast_leads(frames, line, sorted(forecasts, key=lambda row: row[0]))
    positions = [p for _, p in arm if p is not None]
    if positions:
        xs, ys = zip(*positions)
        print(f'Measured paddle x range {100*min(xs):.1f} to {100*max(xs):.1f} cm, '
              f'y range {100*min(ys):.1f} to {100*max(ys):.1f} cm.')
    plans, margins = {}, []
    block_dispatches, ambiguous = 0, 0
    for event in events:
        stamp = event['frame_ns']
        if event['stage'] == 'play_execution_estimate':
            plans[stamp] = event['expected_ns']
        if event['stage'] != 'action_dispatch':
            continue
        commands = {(m, d) for m, _, d, recv in targets.get(stamp, []) if recv <= event['at_ns']}
        if len(commands) != 1:
            ambiguous += 1
            continue
        mode, deadline = commands.pop()
        if mode == 2:
            block_dispatches += 1
            if stamp in plans:
                margins.append((deadline - event['at_ns'] - plans[stamp]) / 1e6)
    print(f'Frame-matched BLOCK dispatches {block_dispatches}, '
          f'{sum(m < 0 for m in margins)}/{len(margins)} estimated late for original deadline. '
          f'Unmatched/ambiguous dispatches across modes {ambiguous}.')
    print('Deadline minus estimated arrival, ms:', summary(margins))
    target_stamps = sorted(targets)
    counts = Counter()
    errors, lead, center_errors = [], [], []
    print(f'At reference line x={line:.3f} m: crossing time (s), puck y, paddle y (cm), first BLOCK lead (ms)')
    for start, crossing, y in observed_crossings(frames, line):
        counts['observed'] += 1
        idx = bisect_left(times, crossing)
        if idx == 0 or idx == len(times):
            continue
        a, b = arm[idx-1], arm[idx]
        if a[1] is None or b[1] is None or not 0 < b[0]-a[0] <= 250_000_000:
            continue
        pos = np.asarray(a[1]) + (np.asarray(b[1])-a[1]) * ((crossing-a[0])/(b[0]-a[0]))
        error = math.hypot(pos[0]-line, pos[1]-y)
        errors.append(error*100)
        center_errors.append(abs(y)*100)
        counts['overlap'] += error <= contact
        stamps = target_stamps[bisect_left(target_stamps,start):bisect_right(target_stamps,crossing)]
        arrivals = [r for s in stamps for m, _, _, r in targets[s] if m == 2 and r < crossing]
        available = (crossing-min(arrivals))/1e6 if arrivals else None
        if available is not None:
            lead.append(available)
        print(f'{(crossing-times[0])/1e9:7.2f} {100*y:7.2f} {100*pos[1]:7.2f} '
              + (f'{available:8.0f}' if arrivals else '    none'))
    print(f'Raw crossing events {counts["observed"]}, with fresh bracketing paddle feedback {len(errors)}. '
          f'Disk overlap at crossing {counts["overlap"]}/{len(errors)}, '
          f'centered stationary reference {sum(v<=100*contact for v in center_errors)}/{len(errors)}.')
    print('Center-to-center separation, cm:', summary(errors))
    print('Earliest observed BLOCK lead in continuous approach, ms:', summary(lead))


if __name__ == '__main__':
    main()
