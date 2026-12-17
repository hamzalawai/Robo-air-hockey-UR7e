"""Compare predicted defense-line crossings with crossings interpolated from a ROS bag."""

import argparse
from bisect import bisect_left
import csv
import math

import numpy as np

from bag_io import read_messages, stamp_ns


def tracked_crossings(states, line):
    observed = []
    previous = None
    for msg in states:
        t = stamp_ns(msg.header.stamp)
        if (msg.status != msg.STATUS_TRACKING or msg.header.frame_id != 'table' or
                not all(map(math.isfinite, (msg.x, msg.y)))):
            previous = None
            continue
        if previous is not None:
            old_t, x, y = previous
            if 0 < t - old_t <= 100_000_000 and x > line >= msg.x:
                fraction = (line - x) / (msg.x - x)
                observed.append((old_t + round(fraction * (t - old_t)),
                                 y + fraction * (msg.y - y)))
        previous = (t, msg.x, msg.y)
    return observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag')
    parser.add_argument('--defense-line-x', type=float, required=True)
    parser.add_argument('--csv', help='optional per-prediction output path')
    options = parser.parse_args()
    puck = '/vision/puck_state'
    observed_topics = ('/prediction/goal_crossing', '/airhockey_preview/prediction/goal_crossing')
    states, predictions = [], []
    for topic, msg, _ in read_messages(options.bag, (puck, *observed_topics)):
        if topic == puck:
            states.append(msg)
        elif msg.will_cross and msg.tracking_valid:
            predictions.append(msg)
    states.sort(key=lambda msg: stamp_ns(msg.header.stamp))
    observed = tracked_crossings(states, options.defense_line_x)
    times = [t for t, _ in observed]
    rows = []
    for msg in predictions:
        predicted_time = stamp_ns(msg.t_cross)
        index = bisect_left(times, predicted_time)
        nearby = [observed[i] for i in (index - 1, index) if 0 <= i < len(observed)]
        nearby = [(t, y) for t, y in nearby if stamp_ns(msg.header.stamp) < t]
        if not nearby:
            continue
        found_time, actual_y = min(nearby, key=lambda hit: abs(hit[0] - predicted_time))
        if abs(predicted_time - found_time) <= 150_000_000:
            rows.append((msg.num_bounces, math.hypot(msg.vx_cross, msg.vy_cross),
                         (msg.y_cross - actual_y) * 1000,
                         (predicted_time - found_time) / 1e6))

    if not rows:
        parser.exit(1, 'No matched prediction and tracked crossing pairs.\n')
    if options.csv:
        with open(options.csv, 'w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(('bounces', 'speed_m_s', 'y_error_mm', 'time_error_ms'))
            writer.writerows(rows)
    print(f'Matched {len(rows)} of {len(predictions)} predictions to {len(observed)} tracked crossings.')
    for label, group in (('direct', [r for r in rows if r[0] == 0]),
                         ('bank', [r for r in rows if r[0] > 0])):
        if group:
            y95 = np.percentile([abs(r[2]) for r in group], 95)
            t95 = np.percentile([abs(r[3]) for r in group], 95)
            print(f'{label}: {len(group)} predictions, p95 |y error| {y95:.1f} mm, '
                  f'p95 |time error| {t95:.1f} ms')


if __name__ == '__main__':
    main()
