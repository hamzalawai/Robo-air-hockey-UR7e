"""Label live trials as scored, blocked, or missed and save the latest shot context."""

import argparse
import csv
from datetime import datetime, timezone
import math
from pathlib import Path
from threading import Thread


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv_path', type=Path)
    options = parser.parse_args()

    from airhockey_msgs.msg import ArmStatus, GoalCrossing, PaddleTarget
    import rclpy
    from rclpy.executors import SingleThreadedExecutor

    rclpy.init(args=[])
    node = rclpy.create_node('airhockey_trial_logger')
    latest = {}

    def crossing(msg):
        if msg.will_cross and msg.tracking_valid:
            latest['crossing'] = msg

    def target(msg):
        if msg.mode in (msg.MODE_BLOCK, msg.MODE_STRIKE, msg.MODE_DRIVE):
            latest['target'] = msg

    node.create_subscription(GoalCrossing, '/prediction/goal_crossing', crossing, 1)
    node.create_subscription(PaddleTarget, '/prediction/paddle_target', target, 1)
    node.create_subscription(ArmStatus, '/ur7e/arm_status',
                             lambda msg: latest.update(arm=msg), 1)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    thread = Thread(target=executor.spin, daemon=True)
    thread.start()
    try:
        with options.csv_path.open('a', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            if not handle.tell():
                writer.writerow(('time_utc', 'outcome', 'note', 'speed_m_s', 'bounces',
                                 'target_mode', 'arm_state', 'arm_message'))
            while rclpy.ok():
                entry = input('Outcome (scored, blocked, missed, quit) and optional note: ').strip()
                outcome, _, note = entry.partition(' ')
                if outcome == 'quit':
                    break
                if outcome not in ('scored', 'blocked', 'missed'):
                    continue
                snapshot = dict(latest)
                shot, aim, arm = (snapshot.get(name) for name in ('crossing', 'target', 'arm'))
                writer.writerow((
                    datetime.now(timezone.utc).isoformat(), outcome, note,
                    math.hypot(shot.vx_cross, shot.vy_cross) if shot else '',
                    shot.num_bounces if shot else '', aim.mode if aim else '',
                    arm.state if arm else '', arm.message if arm else '',
                ))
                handle.flush()
                latest.pop('crossing', None)
                latest.pop('target', None)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        executor.shutdown()
        thread.join()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
