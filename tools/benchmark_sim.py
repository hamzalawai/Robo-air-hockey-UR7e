"""Seeded randomized direct and bank-shot benchmarks, without ROS."""

import argparse
from collections import Counter
import json

import numpy as np

from airhockey_sim import Game, make_scenario, settings
from prediction.puck_physics import predict_crossing


def benchmark(shots, seed, strike=True):
    config = settings()
    rng = np.random.default_rng(seed)
    report = {}
    for name in ('direct', 'bank'):
        outcome = Counter()
        y_errors, time_errors, covered = [], [], []
        later_y, later_time = [], []
        contacts = predictions = 0
        for trial_seed in rng.integers(0, 2**63, size=shots, dtype=np.uint64):
            trial_rng = np.random.default_rng(trial_seed)
            scenario = make_scenario(trial_rng, *config[:2], bank=name == 'bank', randomized=True)
            truth = predict_crossing(scenario.puck, config[1].line_x, scenario.table)
            game = Game(trial_rng, scenario, *config, strike=strike)
            while game.outcome is None:
                game.step()
            outcome[game.outcome] += 1
            contacts += bool(game.contacts)
            estimate = game.first_prediction
            predictions += bool(estimate)
            if estimate and truth:
                _, y, at, std = estimate
                y_errors.append(abs(y - truth.y) * 1000)
                time_errors.append(abs(at - truth.elapsed) * 1000)
                covered.append(abs(y - truth.y) <= std)
                before_cutoff = [sample for sample in game.predictions if sample[0] <= truth.elapsed - .15]
                if before_cutoff:
                    _, y, at, _ = before_cutoff[-1]
                    later_y.append(abs(y - truth.y) * 1000)
                    later_time.append(abs(at - truth.elapsed) * 1000)
        report[name] = {
            'shots': shots, 'outcomes': dict(outcome), 'with_contact': contacts,
            'with_prediction': predictions, 'matched_predictions': len(y_errors),
            'crossing_p95_mm': float(np.percentile(y_errors, 95)) if y_errors else None,
            'timing_p95_ms': float(np.percentile(time_errors, 95)) if time_errors else None,
            'one_sigma_coverage': float(np.mean(covered)) if covered else None,
            'predictions_at_150ms_lead': len(later_y),
            'crossing_at_150ms_p95_mm': float(np.percentile(later_y, 95)) if later_y else None,
            'timing_at_150ms_p95_ms': float(np.percentile(later_time, 95)) if later_time else None,
        }
    return {'seed': seed, 'strike_enabled': strike, **report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shots', type=int, default=1000, help='shots per shot family')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--block-only', action='store_true')
    args = parser.parse_args()
    if args.shots < 1:
        parser.error('--shots must be positive')
    print(json.dumps(benchmark(args.shots, args.seed, not args.block_only), indent=2))


if __name__ == '__main__':
    main()
