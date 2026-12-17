"""Fit linear drag and rail restitution from a CSV or recorded raw puck detections."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from bag_io import read_messages, stamp_ns


def read_shots(path, max_gap=0.12):
    if path.is_file():
        with path.open(newline='', encoding='utf-8') as file:
            groups = defaultdict(list)
            for row in csv.DictReader(file):
                groups[row['shot']].append([float(row[k]) for k in ('t', 'x', 'y')])
        return [np.array(group) for group in groups.values()]
    groups = []
    previous = None
    for _, msg, _ in read_messages(path, ('/vision/puck_detection',)):
        if not msg.detected or msg.header.frame_id != 'table':
            continue
        t = stamp_ns(msg.header.stamp) * 1e-9
        if previous is None or not 0 < t - previous[0] <= max_gap or msg.x > previous[1] + .008:
            groups.append([])
        previous = (t, msg.x, msg.y)
        groups[-1].append(previous)
    return [np.asarray(group) for group in groups]


def free_coordinate(t, drag):
    return -np.expm1(-drag * t) / drag if drag else t


def fit_puck(shots, wall, noise=0.002):
    """Fit x(t) drag on whole shots and vy jumps from separate pre/post rail windows."""
    if not np.isfinite([wall, noise]).all() or min(wall, noise) <= 0:
        raise ValueError('rail position and measurement noise must be positive and finite')
    usable = []
    for points in shots:
        if len(points) < 12 or not np.isfinite(points).all():
            continue
        t, x, y = points.T
        t = t - t[0]
        if (t[-1] < .15 or np.any(np.diff(t) <= 0) or np.max(np.diff(t)) > .12 or
                x[-1] > x[0] - .08 or np.any(np.diff(x) > 4 * noise) or
                np.max(np.abs(y)) > wall + 3 * noise):
            continue
        usable.append((t, x, y))
    if not usable:
        raise ValueError('no clean incoming shots with enough travel to fit drag')

    def residuals(drag, tracks):
        errors = []
        for t, x, _ in tracks:
            u = free_coordinate(t, drag)
            design = np.column_stack((np.ones(len(t)), u))
            errors.extend(x - design @ np.linalg.lstsq(design, x, rcond=None)[0])
        return np.asarray(errors)

    from scipy.optimize import minimize_scalar

    validation = usable[4::5]
    training = [s for index, s in enumerate(usable) if index % 5 != 4]

    def cost(k):
        r = residuals(k, training) / noise
        return float(np.mean(2 * (np.sqrt(1 + r*r) - 1)))

    fit = minimize_scalar(cost, bounds=(0., 8.), method='bounded')
    drag = float(fit.x if fit.success and cost(fit.x) < cost(0.) else 0.)

    def rail_ratios(tracks):
        ratios = []
        for t, _, y in tracks:
            u = free_coordinate(t, drag)
            last_bounce = -np.inf
            for index in range(5, len(t) - 5):
                side = np.sign(y[index])
                if (abs(y[index]) < wall - max(3 * noise, .006) or
                        side * y[index] < max(side * y[index-1], side * y[index+1]) or
                        t[index] - last_bounce < .1):
                    continue
                before = slice(index-5, index-1)
                after = slice(index+2, index+6)
                incoming = np.polyfit(u[before], y[before], 1)[0] * side
                outgoing = np.polyfit(u[after], y[after], 1)[0] * side
                if incoming > .08 and outgoing < -.02 and -.03 <= -outgoing/incoming <= 1.1:
                    ratios.append(-outgoing / incoming)
                    last_bounce = t[index]
        return np.asarray(ratios)

    ratios = rail_ratios(training)
    held_out = rail_ratios(validation)
    e = float(np.clip(np.median(ratios), 0, 1)) if len(ratios) else None
    return {
        'training_shots': len(training), 'validation_shots': len(validation),
        'linear_drag': drag,
        'training_x_rmse_m': float(np.sqrt(np.mean(residuals(drag, training)**2))),
        'validation_x_rmse_m': float(np.sqrt(np.mean(residuals(drag, validation)**2))) if validation else None,
        'training_bounces': len(ratios), 'validation_bounces': len(held_out),
        'wall_restitution': e,
        'wall_restitution_std': float(1.4826 * np.median(np.abs(ratios - np.median(ratios)))) if len(ratios) > 1 else None,
        'validation_restitution_mae': float(np.mean(np.abs(held_out - e))) if len(held_out) and e is not None else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path, help='bag directory or CSV with shot,t,x,y (seconds, meters)')
    parser.add_argument('--table-config', type=Path, required=True)
    parser.add_argument('--output', type=Path, help='optional ROS calibration YAML for review')
    args = parser.parse_args()
    table = yaml.safe_load(args.table_config.read_text())['/**']['ros__parameters']
    if not 0 < table['puck_radius'] < table['table_width'] / 2:
        parser.error('supply the measured puck radius and inner width')
    result = fit_puck(read_shots(args.recording), table['table_width']/2 - table['puck_radius'])
    print(yaml.safe_dump(result, sort_keys=False), end='')
    if args.output:
        values = {k: result[k] for k in ('linear_drag', 'wall_restitution', 'wall_restitution_std')
                  if result[k] is not None}
        overrides = {name: {'ros__parameters': values.copy()}
                     for name in ('trajectory_predictor_node', 'puck_tracker_node')}
        with args.output.open('x', encoding='utf-8') as file:
            yaml.safe_dump(overrides, file, sort_keys=False)


if __name__ == '__main__':
    main()
