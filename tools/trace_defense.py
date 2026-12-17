"""Record and analyze a supervised air hockey round with the auto-calibrated overhead webcam."""

import argparse
import datetime
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time

from airhockey_msgs.msg import PaddleTarget, StrikeWindow, TableCalibration
from rcl_interfaces.msg import Log
from rcl_interfaces.srv import SetParameters
from sensor_msgs.msg import JointState
from std_msgs.msg import String
import rclpy
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions


REQUIRED_TOPICS = {
    '/airhockey/timing': String,
    '/prediction/paddle_target': PaddleTarget,
    '/joint_states': JointState,
}


def stop_group(process, *, interrupt_timeout=20, terminate_timeout=18):
    """Wait for the round's whole session-owned process group, including ros2 run's child."""
    if process is None:
        return
    for sig, grace in ((signal.SIGINT, interrupt_timeout), (signal.SIGTERM, terminate_timeout)):
        try:
            os.killpg(process.pid, sig)
            deadline = time.monotonic() + grace
            while True:
                process.poll()  # Reap our child even if a descendant is still running.
                os.killpg(process.pid, 0)
                if time.monotonic() >= deadline:
                    break
                time.sleep(.1)
        except ProcessLookupError:
            process.poll()
            return
        if sig == signal.SIGINT:
            print(f'Round process group {process.pid} is still shutting down. Sending SIGTERM.', flush=True)
    raise RuntimeError(f'Round process group {process.pid} is still present. Verify shutdown before restarting.')


def wait_for_calibration(mode='defense'):
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('defense_calibration_check')
    fit = None

    def on_fit(msg):
        nonlocal fit
        fit = msg

    def on_log(msg):
        if msg.name == 'puck_tracker_node' and 'webcam auto calibration paused' in msg.msg:
            print(msg.msg, flush=True)

    try:
        node.create_subscription(TableCalibration, '/vision/table_calibration', on_fit,
                                 qos_profile_sensor_data)
        node.create_subscription(Log, '/rosout', on_log, qos_profile_sensor_data)
        print(f'Waiting for a fresh valid webcam fit. {mode.title()} starts automatically once ready. '
              'Press Ctrl+C to stop before adjusting the table or tags.', flush=True)
        next_status = time.monotonic() + 8
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.25)
            if fit is not None and fit.valid:
                stamp = fit.header.stamp
                age_ns = node.get_clock().now().nanoseconds - (stamp.sec * 10**9 + stamp.nanosec)
                if 0 <= age_ns <= 2 * 10**9:
                    print(f'Webcam fit accepted ({fit.reprojection_error:.2f} px RMS).', flush=True)
                    return
            if time.monotonic() >= next_status:
                status = ('Check that the overhead tracker is running.'
                          if not node.count_publishers('/vision/table_calibration')
                          else 'Check both tags are visible and match the measured layout.')
                print(f'{mode.title()} still waiting for calibration. {status}', flush=True)
                next_status = time.monotonic() + 15
        raise RuntimeError('ROS shut down while waiting for webcam calibration.')
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def enable_timing():
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('defense_timing_setup')
    try:
        request = SetParameters.Request(parameters=[
            Parameter('trace_timing', value=True).to_parameter_msg()])
        for name in ('puck_tracker_node', 'trajectory_predictor_node', 'intercept_planner_node'):
            client = node.create_client(SetParameters, f'/{name}/set_parameters')
            if not client.wait_for_service(timeout_sec=6):
                raise RuntimeError(f'/{name}/set_parameters unavailable. Check the '
                                   + ('overhead vision launch.' if name == 'puck_tracker_node'
                                      else 'live prediction launch.'))
            future = client.call_async(request)
            rclpy.spin_until_future_complete(node, future, timeout_sec=6)
            if not future.done():
                raise RuntimeError(f'/{name} timed out enabling trace_timing.')
            results = future.result().results
            if not results or not results[0].successful:
                reason = results[0].reason if results else 'empty response'
                raise RuntimeError(f'/{name} rejected trace_timing: {reason}')
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def wait_for_recorder(recorder, required=REQUIRED_TOPICS):
    # A second SQLite connection can lock rosbag's writer on the lab NFS mount.
    # Observe the ROS graph and require a fresh sample after recorder discovery.
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('defense_recorder_check')
    seen, subscribed = set(), set()
    try:
        def callback_for(topic):
            def on_sample(msg):
                if topic in subscribed:
                    seen.add(topic)
            return on_sample

        for topic, message_type in required.items():
            node.create_subscription(message_type, topic, callback_for(topic), qos_profile_sensor_data)
        deadline = time.monotonic() + 12
        while True:
            if recorder.poll() is not None:
                raise RuntimeError(f'Recorder exited during startup (status {recorder.returncode}).')
            subscribed = {topic for topic in required if any(
                endpoint.node_name == 'rosbag2_recorder'
                for endpoint in node.get_subscriptions_info_by_topic(topic))}
            missing = required.keys() - (subscribed & seen)
            if not missing:
                return
            if time.monotonic() >= deadline:
                raise RuntimeError('Waiting for recorder subscriptions and live data timed out on '
                                   + ', '.join(sorted(missing)))
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def check_saved_topics(bag, required=REQUIRED_TOPICS):
    missing = set(required)
    for path in bag.glob('*.db3'):
        with sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True) as db:
            for topic in list(missing):
                if db.execute('SELECT 1 FROM messages WHERE topic_id = '
                              '(SELECT id FROM topics WHERE name = ?) LIMIT 1', (topic,)).fetchone():
                    missing.remove(topic)
    if missing:
        raise RuntimeError('Saved bag is missing samples on ' + ', '.join(sorted(missing)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--offense-test', action='store_true', help='record an Offense Test round')
    modes.add_argument('--offense', action='store_true', help='enable checked one-touch returns')
    parser.add_argument('--images', action='store_true', help='also capture full-rate raw camera frames')
    parser.add_argument('--current-height', action='store_true', help='play at the current stationary wrist pose')
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parents[1])
    mode = 'offense_test' if args.offense_test else 'offense' if args.offense else 'defense'
    required = dict(REQUIRED_TOPICS)
    mode_args = []
    if mode != 'defense':
        required['/prediction/strike_window'] = StrikeWindow
        mode_args.append('--offense')
    wait_for_calibration(mode)
    enable_timing()

    bag = Path('bags').resolve() / datetime.datetime.now().strftime(f'{mode}_%Y%m%d_%H%M%S_%f')
    print(f'Recording to {bag}. Ctrl+C ends the round.', flush=True)
    command = ['bash', 'tools/record_shots.sh', str(bag), *mode_args]
    if args.images:
        command.append('--images')
    recorder = subprocess.Popen(command, start_new_session=True)
    controller = None
    try:
        wait_for_recorder(recorder, required)
        print('Recorder subscribed. Timing, paddle targets and joint states are live.', flush=True)
        start = ['bash', 'tools/start_defense.sh', '--restore-speed', *mode_args]
        if args.current_height:
            start.append('--current-height')
        controller = subprocess.Popen(start, start_new_session=True)
        while controller.poll() is None:
            if recorder.poll() is not None:
                raise RuntimeError(f'Recorder exited during {mode}')
            time.sleep(.2)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            stop_group(controller)
        finally:
            stop_group(recorder)
    print(f'Round saved to {bag}', flush=True)
    check_saved_topics(bag, required)
    for script in ('measure_latency.py', 'audit_defense.py'):
        report = subprocess.Popen([sys.executable, str(Path('tools') / script), str(bag)],
                                  start_new_session=True)
        try:
            report.wait()
        except KeyboardInterrupt:
            report.terminate()
            report.wait()
            print(f'Reports interrupted. Recording is saved. To analyze it later, run:\n'
                  f'python3 tools/measure_latency.py "{bag}"\n'
                  f'python3 tools/audit_defense.py "{bag}"', flush=True)
            return 130
    return controller.returncode if controller and controller.returncode not in (130, -signal.SIGINT) else 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
