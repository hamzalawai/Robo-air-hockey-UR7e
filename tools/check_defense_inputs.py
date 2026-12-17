"""Wait for one live publisher per gameplay input before enabling play."""

import argparse
import sys
import time

import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from ur_dashboard_msgs.msg import SafetyMode

from airhockey_msgs.msg import GoalCrossing, PaddleTarget, PuckState, StrikeWindow


INPUTS = {
    '/vision/puck_state': PuckState,
    '/prediction/goal_crossing': GoalCrossing,
    '/prediction/paddle_target': PaddleTarget,
}


def wait_for_inputs(node, timeout=12.0, *, offense=False):
    inputs = dict(INPUTS)
    if offense:
        inputs['/prediction/strike_window'] = StrikeWindow
    received = {}
    safety_mode = None

    def on_safety(msg):
        nonlocal safety_mode
        safety_mode = msg.mode

    # The driver publishes this state on changes, including a stop that may
    # have occurred before the round began.
    node.create_subscription(SafetyMode, '/io_and_status_controller/safety_mode', on_safety,
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    for topic, msg_type in inputs.items():
        def on_sample(_msg, *, name=topic):
            received[name] = time.monotonic()
        node.create_subscription(msg_type, topic, on_sample, qos_profile_sensor_data)

    deadline = time.monotonic() + timeout
    last_publishers = {}
    stable_since = time.monotonic()
    while rclpy.ok():
        nodes = {name for name, ns in node.get_node_names_and_namespaces() if ns == '/'}
        if 'adjust_height' in nodes:
            raise RuntimeError('Finish the height adjustment before starting gameplay.')
        if 'arm_controller_node' in nodes:
            raise RuntimeError('Stop the running arm controller before starting gameplay.')
        publishers = {}
        for topic in inputs:
            endpoints = node.get_publishers_info_by_topic(topic)
            if len(endpoints) > 1:
                names = ', '.join(f'{ep.node_namespace.rstrip("/")}/{ep.node_name}' for ep in endpoints)
                raise RuntimeError(f'{topic} has {len(endpoints)} publishers ({names}). Stop the extra publisher.')
            if endpoints:
                publishers[topic] = bytes(endpoints[0].endpoint_gid)

        now = time.monotonic()
        if publishers != last_publishers:
            stable_since, last_publishers = now, publishers
        # Allow discovery to settle. Count only data received after the current
        # set of endpoints appeared, including HOLD targets while the arm is idle.
        problems = []
        if safety_mode is None:
            problems.append('no robot safety-mode feedback')
        elif safety_mode != SafetyMode.NORMAL:
            label = next((name for name in dir(SafetyMode) if name.isupper()
                          and getattr(SafetyMode, name) == safety_mode), str(safety_mode))
            raise RuntimeError(f'Gameplay stopped before requesting play speed. UR safety mode is {label}. '
                               'Check the pendant fault and have the station operator address the cause before retrying.')
        for topic in inputs:
            if topic not in publishers:
                problems.append(f'{topic} has no discovered publisher')
            elif topic not in received or received[topic] <= stable_since or now - received[topic] > 0.5:
                problems.append(f'{topic} has a publisher but no recent message')
        if not problems:
            # A recorder can also request strike windows. The planner itself must be
            # listening to the right input before changing the slider or arming strokes.
            listening = any(ep.node_name == 'intercept_planner_node' and ep.node_namespace == '/'
                            for ep in node.get_subscriptions_info_by_topic('/prediction/strike_window'))
            if listening != offense:
                problems.append('planner mode differs from the requested gameplay mode')
        if not problems and now - stable_since >= 1.0:
            return
        if now >= deadline:
            detail = ', '.join(problems) or 'publisher set is still changing'
            raise RuntimeError(f'Gameplay inputs unready after {timeout:g} s: {detail}. Check vision and live prediction.')
        next_check = min(deadline, now + 0.1)
        while rclpy.ok() and time.monotonic() < next_check:
            rclpy.spin_once(node, timeout_sec=max(0.0, next_check - time.monotonic()))
    raise RuntimeError('ROS shut down while checking gameplay inputs.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offense', action='store_true')
    args = parser.parse_args()
    rclpy.init(args=[])
    node = rclpy.create_node('defense_input_check')
    try:
        mode = 'Offense' if args.offense else 'Defense'
        print(f'Checking live inputs and planner mode for {mode.lower()}.', flush=True)
        wait_for_inputs(node, offense=args.offense)
        print(f'{mode} inputs ready.', flush=True)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    try:
        main()
    except RuntimeError as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit(130)
