"""Summarize frame delivery, planning, action and observed motion timing from a bag."""

import argparse
from collections import Counter, defaultdict
from bisect import bisect_left
import csv
import json
import math

import numpy as np

from bag_io import read_messages, stamp_ns


ARM_JOINTS = ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
              'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')
SCALE_TOPIC = '/speed_scaling_state_broadcaster/speed_scaling'


def stage_samples(events, joint_samples):
    rows = []

    def add(metric, frame, duration):
        rows.append((metric, frame, duration / 1e6))

    visions, attempts = {}, defaultdict(dict)
    for event in events:
        stage, frame = event['stage'], event['frame_ns']
        if stage == 'vision':
            visions[frame] = event['publish_ns']
            add('camera_read_wait', frame, event['read_wait_ns'])
        if stage == 'arm_target':
            add('capture_to_arm_target_callback', frame, event['receive_ns'] - frame)
        if stage == 'action_dispatch':
            add('capture_to_dispatch', frame, event['at_ns'] - frame)
        if 'processing_ns' in event:
            add(stage + '_processing', frame, event['processing_ns'])
        if stage == 'play_retime':
            add('moveit_nominal_duration', frame, event['original_ns'])
            add('limited_nominal_duration', frame, event['nominal_ns'])
        if stage == 'play_execution_estimate':
            add('estimated_scaled_execution', frame, event['expected_ns'])
        if 'attempt' in event:
            attempts[(frame, event['attempt'])][stage] = event['at_ns']
    for event in events:
        frame = event['frame_ns']
        if event['stage'] == 'prediction' and frame in visions:
            add('vision_publish_to_prediction_callback', frame, event['receive_ns'] - visions[frame])

    joint_samples = sorted(joint_samples, key=lambda sample: sample[0])
    stamps = [sample[0] for sample in joint_samples]
    for (frame, _), times in attempts.items():
        dispatch = times.get('action_dispatch')
        if dispatch is None:
            continue
        if 'cancel_requested' in times:
            add('dispatch_to_cancel_request', frame, times['cancel_requested'] - dispatch)
        if 'action_accepted' in times:
            add('controller_ack', frame, times['action_accepted'] - dispatch)
        if 'action_terminal' in times:
            add('dispatch_to_terminal', frame, times['action_terminal'] - dispatch)
            if 'cancel_requested' in times:
                add('cancel_to_terminal', frame, times['action_terminal'] - times['cancel_requested'])
        i = bisect_left(stamps, dispatch)
        if 'action_terminal' not in times or 'action_accepted' not in times or i < 2:
            continue
        baseline = joint_samples[i-1][1]
        if (dispatch - stamps[i-2] > 100_000_000 or
                max(abs(a-b) for a, b in zip(baseline, joint_samples[i-2][1])) >= .002):
            continue
        cutoff = min(times['action_terminal'], times.get('cancel_requested', math.inf))
        for stamp, positions in joint_samples[i:bisect_left(stamps, cutoff)]:
            if max(abs(a-b) for a, b in zip(baseline, positions)) >= .002:
                add('dispatch_to_observed_joint_motion', frame, stamp - dispatch)
                add('frame_delivery_to_observed_joint_motion', frame, stamp - frame)
                break
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', help='bag directory on the lab PC')
    parser.add_argument('--csv', help='optional per-message CSV output path')
    parser.add_argument('--stages-csv', help='optional per-stage CSV output path')
    options = parser.parse_args()
    topics = ('/vision/puck_state', '/prediction/goal_crossing', '/prediction/paddle_target',
              '/airhockey_preview/prediction/goal_crossing',
              '/airhockey_preview/prediction/paddle_target')
    samples = defaultdict(list)
    rows = []
    events, joints, scaling, map_sizes = [], [], [], []
    seen = set()
    for topic, msg, received in read_messages(options.bag, (*topics, '/airhockey/timing', '/ur7e/play_travel_times',
                                                           '/joint_states', SCALE_TOPIC)):
        seen.add(topic)
        if topic == '/ur7e/play_travel_times':
            map_sizes.append(len(msg.duration))
            continue
        if topic == SCALE_TOPIC:
            if math.isfinite(msg.data) and 0 <= msg.data <= 100:
                scaling.append(msg.data)
            continue
        if topic == '/airhockey/timing':
            try:
                event = json.loads(msg.data)
                if isinstance(event, dict) and isinstance(event.get('frame_ns'), int):
                    events.append(event)
            except (ValueError, TypeError):
                continue
            continue
        if topic == '/joint_states':
            positions = dict(zip(msg.name, msg.position))
            ordered = tuple(positions.get(name, math.nan) for name in ARM_JOINTS)
            if all(map(math.isfinite, ordered)):
                joints.append((stamp_ns(msg.header.stamp), ordered))
            continue
        if topic.endswith('paddle_target') and msg.mode == msg.MODE_HOLD:
            continue  # A watchdog HOLD may carry the local decision timestamp.
        capture = stamp_ns(msg.header.stamp)
        if capture <= 0:
            continue
        latency = (received - capture) / 1e6
        samples[topic].append(latency)
        if options.csv:
            rows.append((topic, capture, received, latency))
    if options.csv:
        with open(options.csv, 'w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(('topic', 'frame_stamp_ns', 'recorded_ns', 'latency_ms'))
            writer.writerows(rows)
    if not samples and not events:
        parser.exit(1, 'No timestamped prediction or puck observations found.\n')
    if '/vision/puck_state' not in seen or not any(t.endswith('/paddle_target') for t in seen):
        print('Missing puck states or paddle targets. Check the recorder workspace overlay and publishers.')
    counts = Counter(e['stage'] for e in events)
    print(f"Traced action dispatches {counts['action_dispatch']}, cancel requests {counts['cancel_requested']}.")
    offense = Counter(e['offense_action'] for e in events
                      if e['stage'] == 'intercept' and e.get('published') and 'offense_action' in e)
    if offense:
        print(f"Offense target updates included {offense['stage']} staging, {offense['windup']} wind-ups, "
              f"{offense['recover']} recovery positions, {offense['redirect']} passive redirects, "
              f"{offense['swing']} swing updates and {offense['fallback']} using the defense planner. "
              f"The arm evaluated {counts['strike_path']} contact paths.")
    for event in events:
        if event['stage'].startswith('play_recovery_'):
            elapsed = f" ({event['elapsed_ms']} ms)" if 'elapsed_ms' in event else ''
            print(f"{event['stage']} goal {event['goal_id']}: {event['reason']}{elapsed}")
    print(f"Prepared travel maps received {len(map_sizes)}, largest map {max(map_sizes, default=0)} endpoints. "
          f"Exact prepared profile reused for {counts['prepared_profile_hit']}/{counts['play_retime']} live plans.")
    for reason, count in Counter(e['reason'] for e in events if e['stage'] == 'play_guard_stop').most_common():
        print(f'Play guard stopped {count} move(s): {reason}')
    for stage in ('arm_target', 'play_skip', 'play_outcome'):
        reasons = Counter(e['reason'] for e in events if e['stage'] == stage)
        if reasons:
            print(f'{stage}: {dict(reasons.most_common())}')
    outcomes = Counter((e['status'], e.get('error_code')) for e in events
                       if e['stage'] == 'action_terminal' and 'status' in e)
    if outcomes or counts['action_rejected']:
        print(f"Action server rejections {counts['action_rejected']}, terminal (status, error_code): {dict(outcomes)}")
    if not counts['action_dispatch']:
        print('No frame-to-arm latency can be measured in this recording.')
    if scaling:
        print(f'UR speed scaling {min(scaling):.1f}–{max(scaling):.1f}% '
              f'(median {np.median(scaling):.1f}%).')
    elif counts['action_dispatch']:
        print('Driver speed scaling was not recorded for these actions.')
    for topic, values in samples.items():
        p50, p95 = np.percentile(values, (50, 95))
        print(f'{topic}: {len(values)} samples, median {p50:.1f} ms, p95 {p95:.1f} ms')
        if min(values) < -2:
            print('  The bag contains negative delays. Check clock synchronization.')
    stages = stage_samples(events, joints)
    if options.stages_csv:
        with open(options.stages_csv, 'w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(('stage', 'frame_stamp_ns', 'duration_ms'))
            writer.writerows(stages)
    by_stage = defaultdict(list)
    for name, _, duration in stages:
        by_stage[name].append(duration)
    for name, values in by_stage.items():
        p50, p95 = np.percentile(values, (50, 95))
        print(f'{name}: {len(values)} samples, median {p50:.1f} ms, p95 {p95:.1f} ms')
        if min(values) < -2:
            print('  Negative stage samples. Check clock synchronization.')


if __name__ == '__main__':
    main()
