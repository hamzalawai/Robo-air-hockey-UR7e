"""Operator terminal for station.launch.py. Each child has one owner through shutdown."""

from contextlib import ExitStack, contextmanager
import fcntl
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time


def stop(process, grace):
    if process.poll() is not None:
        return
    for sig, seconds in ((signal.SIGINT, grace), (signal.SIGTERM, 5), (signal.SIGKILL, 2)):
        try:
            if sig == signal.SIGINT and process.args[:2] == ['ros2', 'launch']:
                # The launcher forwards this interrupt to its children.
                process.send_signal(sig)
            else:
                os.killpg(process.pid, sig)
            process.wait(timeout=seconds)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue


class Station:
    def __init__(self, cleanup, log):
        self.cleanup = cleanup
        self.log = log
        self.services = {}

    def check_services(self):
        for label, proc in self.services.items():
            if proc.poll() is not None:
                raise RuntimeError(f'{label} exited ({proc.returncode}). See {self.log.name}')

    def start(self, label, args):
        self.check_services()
        print(f'Starting {label}.', flush=True)
        proc = subprocess.Popen(args, start_new_session=True, stdin=subprocess.DEVNULL,
                                stdout=self.log, stderr=subprocess.STDOUT)
        self.cleanup.callback(stop, proc, 8)
        self.services[label] = proc

    def run(self, args, *, operator=False, timeout=None, grace=8):
        """Only an interactive foreground task may read the operator's terminal."""
        self.check_services()
        proc = subprocess.Popen(args, start_new_session=True,
                                stdin=None if operator else subprocess.DEVNULL,
                                stdout=None if operator else self.log, stderr=subprocess.STDOUT)
        started = time.monotonic()
        try:
            while proc.poll() is None:
                self.check_services()
                if timeout is not None and time.monotonic() - started >= timeout:
                    return False
                time.sleep(.1)
            return proc.returncode == 0
        finally:
            stop(proc, grace)

    def answer(self, prompt):
        print(f'\n{prompt}', flush=True)
        while not select.select([sys.stdin], [], [], .25)[0]:
            self.check_services()
        self.check_services()
        line = sys.stdin.readline()
        if not line or line.strip().lower() == 'q':
            raise EOFError
        return line.strip().lower()

    def enter(self, prompt):
        while self.answer(f'{prompt} Press Enter to continue or q to quit.'):
            pass

    def sample(self, topic, msg_type, *args):
        while not self.run(['ros2', 'topic', 'echo', '--no-daemon', '--once', *args, topic, msg_type],
                           timeout=12):
            self.enter(f'Waiting for {topic}. Check the station and {self.log.name}.')


def node_names():
    output = subprocess.check_output(['ros2', 'node', 'list', '--no-daemon', '--spin-time', '2'],
                                     text=True, timeout=12)
    return set(output.splitlines())


def check_conflicts(names):
    conflicts = names & {'/arm_controller_node', '/adjust_height', '/pick_striker', '/move_group', '/camera/camera',
                         '/wrist_camera_tf', '/striker_detector', '/play_box_markers', '/puck_tracker_node',
                         '/trajectory_predictor_node', '/intercept_planner_node'}
    if conflicts:
        raise RuntimeError('Stop the previous station launches and retry. Already running: '
                           + ', '.join(sorted(conflicts)))


DRIVER_NODES = {'/controller_manager', '/ur_ros2_control_node', '/io_and_status_controller', '/dashboard_client'}


def start_prediction(station, arm, mode='defense'):
    station.start('prediction', ['ros2', 'launch', 'airhockey_bringup', 'prediction.launch.py',
                                f'enable_strike:={str(mode != "defense").lower()}', f'arm_config:={arm}'])


def request_pickup_speed(station):
    """Retry a lost service reply on the same ROS client. The caller verifies actual speed."""
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from ur_msgs.srv import SetSpeedSliderFraction

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('station_pickup_speed')
    try:
        client = node.create_client(SetSpeedSliderFraction, '/io_and_status_controller/set_speed_slider')
        request = SetSpeedSliderFraction.Request(speed_slider_fraction=0.20)
        for attempt in range(2):
            station.check_services()
            if not client.wait_for_service(timeout_sec=4):
                print('Pickup speed service has not appeared.', flush=True)
                continue
            future = client.call_async(request)
            rclpy.spin_until_future_complete(node, future, timeout_sec=4)
            if future.done():
                if future.result().success:
                    return True
                print('The driver declined the pickup speed request.', flush=True)
                return False
            client.remove_pending_request(future)
            print(f'No driver reply to 20% request (attempt {attempt + 1}/2).', flush=True)
        return False
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def start_gameplay(station, arm, registration, pose, params, mode):
    from ament_index_python.packages import get_package_share_directory
    from ur7e.play_box import load_registration

    names = node_names()
    busy = names & {'/arm_controller_node', '/adjust_height', '/pick_striker', '/home_arm', '/move_to_point', '/slide_y'}
    if busy:
        raise RuntimeError('Stop the active arm motion process before gameplay: ' + ', '.join(sorted(busy)))
    predictors = {'/trajectory_predictor_node', '/intercept_planner_node'}
    if names & predictors and not predictors <= names:
        raise RuntimeError('Only part of prediction is running. Stop that prediction launch and retry.')
    load_registration(registration)
    if not names & DRIVER_NODES:
        # The lab gripper launch initializes the gripper on startup. A held
        # striker only needs the UR driver and the station's kinematics file.
        ip, robot = os.getenv('EE106_UR_ROBOT_IP'), os.getenv('EE106_UR_ROBOT_NAME')
        if not ip or not robot:
            raise RuntimeError('Start gameplay in the lab ros2 distrobox with the station robot IP and name set.')
        calib = Path(get_package_share_directory('ur7e_utils')) / 'calibration' / f'{robot}_calibration.yaml'
        if not calib.is_file():
            raise RuntimeError(f'Missing lab robot calibration {calib}')
        station.start('lab arm driver', ['ros2', 'launch', 'ur_robot_driver', 'ur_control.launch.py',
                      'ur_type:=ur7e', f'robot_ip:={ip}', f'kinematics_params_file:={calib}',
                      'headless_mode:=true', 'launch_rviz:=false'])
    if '/move_group' not in names:
        station.start('MoveIt', ['ros2', 'launch', 'ur7e', 'station_moveit.launch.py',
                                 'ur_type:=ur7e', 'launch_rviz:=false'])
    if '/play_box_markers' not in names:
        station.start('safety box', ['ros2', 'run', 'ur7e', 'play_box_markers', *params])
    if '/puck_tracker_node' not in names:
        rviz = 'false' if names & {'/station_view', '/vision_rviz', '/rviz2'} else 'true'
        station.start('overhead puck tracking', ['ros2', 'launch', 'airhockey_bringup', 'vision.launch.py',
                      f'rviz:={rviz}', f'camera_pose_path:={pose}'])
    elif not station.run(['ros2', 'param', 'set', '/puck_tracker_node', 'tracking_enabled', 'true'], timeout=12):
        raise RuntimeError('Could not enable overhead puck tracking.')
    if not predictors <= names:
        start_prediction(station, arm, mode)
    station.sample('/joint_states', 'sensor_msgs/msg/JointState', '--field', 'header.frame_id',
                   '--qos-reliability', 'best_effort')
    station.sample('/ur7e/play_box_markers', 'visualization_msgs/msg/MarkerArray')
    station.sample('/prediction/paddle_target', 'airhockey_msgs/msg/PaddleTarget', '--field', 'mode')


def guide(station, root, *, gameplay_only=False):
    arm = root / 'install/ur7e/share/ur7e/config/ur7e.yaml'
    calibration = root / 'src/vision/calibration'
    pose = calibration / 'camera_pose.yaml'
    layout = calibration / 'marker_layout.yaml'
    registration = root / 'table_to_base_live.yaml'
    defense = root / 'tools/trace_defense.py'
    for path in (arm, pose, registration if gameplay_only else layout, defense):
        if not path.is_file():
            raise RuntimeError(f'Missing {path}. Run from the built station repository or set workspace:=/path/to/repo.')
    os.chdir(root)
    params = ['--ros-args', '--params-file', str(arm), '-p', f'table_registration:={registration}']
    print(f'Station setup output goes to {station.log.name}. Ctrl+C stops the session.', flush=True)
    if gameplay_only:
        mode = choose_mode(station, 'Striker held at playing height. ')
        start_gameplay(station, arm, registration, pose, params, mode)
    else:
        check_conflicts(node_names())
        prepare_striker(station, arm, registration, pose, layout, params)
        mode = choose_mode(station, '4. ')
    with planner_mode(station, mode):
        print(f'Starting traced {mode}. Press Ctrl+C to stop and restore pickup speed.', flush=True)
        command = [sys.executable, str(defense)]
        if mode != 'defense':
            command.append('--' + mode.replace(' ', '-'))
        if gameplay_only:
            command.append('--current-height')
        # Allow both the controller and recorder to finish their group shutdown.
        while not station.run(command, operator=True, grace=80):
            station.enter(f'{mode.title()} stopped. Check the error above and confirm 20% on the pendant. '
                          'To retry, the striker must be held at playing height, stationary inside the '
                          'green box, with the arm area clear. The retry uses the current pose.')
            if '--current-height' not in command:
                command.append('--current-height')


@contextmanager
def planner_mode(station, mode):
    """Select the forecast input on the existing planner before launching the round."""
    import rclpy
    from rcl_interfaces.msg import ParameterType
    from rcl_interfaces.srv import GetParameters, SetParametersAtomically
    from rclpy.parameter import Parameter
    from rclpy.signals import SignalHandlerOptions

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('station_gameplay_mode')
    planner = '/intercept_planner_node'
    keys = ['strike_enabled', 'offense_test']

    def call(service, suffix, request):
        client = node.create_client(service, f'{planner}/{suffix}')
        try:
            if not client.wait_for_service(timeout_sec=6):
                raise RuntimeError(f'{planner}/{suffix} unavailable.')
            future = client.call_async(request)
            rclpy.spin_until_future_complete(node, future, timeout_sec=6)
            if not future.done():
                raise RuntimeError(f'{planner}/{suffix} timed out.')
            return future.result()
        finally:
            node.destroy_client(client)

    def select(values):
        params = [Parameter(key, value=value).to_parameter_msg() for key, value in zip(keys, values)]
        reply = call(SetParametersAtomically, 'set_parameters_atomically',
                     SetParametersAtomically.Request(parameters=params))
        if not reply.result.successful:
            raise RuntimeError(f'The planner declined the gameplay mode: {reply.result.reason}')

    try:
        values = call(GetParameters, 'get_parameters', GetParameters.Request(names=keys)).values
        if len(values) != len(keys) or any(v.type != ParameterType.PARAMETER_BOOL for v in values):
            raise RuntimeError('The running planner lacks gameplay mode selection. Restart prediction from this build.')
        previous = [v.bool_value for v in values]
        enabled = [mode != 'defense', mode == 'offense test']
        changed = enabled != previous
        if changed:
            deadline = time.monotonic() + 6
            while True:
                names = [name for name, ns in node.get_node_names_and_namespaces() if ns == '/']
                if 'arm_controller_node' in names or names.count('intercept_planner_node') > 1:
                    raise RuntimeError('Switching mode requires one station planner and a stopped play controller.')
                if 'intercept_planner_node' in names:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError('The station planner was not discovered. Check the prediction launch.')
                rclpy.spin_once(node, timeout_sec=0.1)
        try:
            if changed:
                select(enabled)
            yield
        finally:
            # Owned nodes stop with this launch. Return a borrowed planner to its previous mode.
            if changed and 'prediction' not in station.services:
                select(previous)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def prepare_striker(station, arm, registration, pose, layout, params):
    station.start('wrist RealSense, MoveIt and station RViz', [
        'ros2', 'launch', 'ur7e', 'pick.launch.py', 'start_detector:=false', 'rviz_view:=station',
        f'config:={arm}', f'table_registration:={registration}'])
    station.start('overhead webcam preview', ['ros2', 'launch', 'airhockey_bringup', 'vision.launch.py',
                  'rviz:=false', 'tracking_enabled:=false', f'camera_pose_path:={pose}'])
    for topic in ('/camera/camera/color/image_raw', '/vision/debug_image'):
        station.sample(topic, 'sensor_msgs/msg/Image', '--field', 'header.frame_id',
                       '--qos-reliability', 'best_effort')
    station.enter('1. Check both live images in RViz: Wrist color and Webcam debug.')

    if not os.environ.get('EE106_UR_ROBOT_IP'):
        raise RuntimeError('The lab shell needs EE106_UR_ROBOT_IP for the gripper. Run the station in the ros2 distrobox.')
    names = node_names()
    if names & DRIVER_NODES:
        print('Using the running lab driver.', flush=True)
    else:
        station.start('lab driver and gripper communications', ['ros2', 'launch', 'ur7e_utils', 'ur7e_gripper.launch.py'])
    station.sample('/joint_states', 'sensor_msgs/msg/JointState', '--field', 'header.frame_id',
                   '--qos-reliability', 'best_effort')
    if not registration.is_file():
        station.enter('First table registration. Hold the arm still with both tags visible in the wrist image.')
        if not station.run(['ros2', 'run', 'vision', 'table_to_base_aruco', '--layout', str(layout),
                            '--output', str(registration)], operator=True, timeout=90):
            raise RuntimeError('Could not register the table from the wrist camera.')
    station.start('safety box', ['ros2', 'run', 'ur7e', 'play_box_markers', *params])
    station.start('striker and crease detector', ['ros2', 'run', 'ur7e', 'striker_detector_node', *params])
    if not station.run(['ros2', 'param', 'set', '/puck_tracker_node', 'tracking_enabled', 'true'], timeout=12):
        raise RuntimeError('Could not enable overhead puck tracking. Check the station setup log.')
    start_prediction(station, arm)
    station.sample('/ur7e/play_box_markers', 'visualization_msgs/msg/MarkerArray')
    station.sample('/vision/puck_state', 'airhockey_msgs/msg/PuckState', '--field', 'header.frame_id',
                   '--qos-reliability', 'best_effort')
    station.sample('/prediction/paddle_target', 'airhockey_msgs/msg/PaddleTarget', '--field', 'mode')
    station.enter('2. Check the green play box and puck in the RViz webcam view. Clear the arm area for pickup.')

    print('3. Setting pickup speed to 20%. Follow the picker prompts. At PLACE HEIGHT use d 2 or u 2 '
          'to jog in millimeters, then press Enter to save.', flush=True)
    if not request_pickup_speed(station):
        station.enter('Set or verify 20% on the physical pendant. The station will check live speed before pickup.')
    station.sample('/speed_scaling_state_broadcaster/speed_scaling', 'std_msgs/msg/Float64',
                   '--filter', 'abs(m.data - 20.0) < 1.0')
    if not station.run(['ros2', 'run', 'ur7e', 'pick_striker', '--place', *params, '-p', f'marker_layout:={layout}'],
                       operator=True):
        raise RuntimeError('Pick and place stopped before the striker height was saved.')


def choose_mode(station, prefix):
    modes = ('Defense', 'Offense', 'Offense Test')
    while True:
        menu = '\n'.join(f'  {i}. {name}' for i, name in enumerate(modes, 1))
        choice = station.answer(f'{prefix}Select gameplay mode\n{menu}\nEnter 1–3 or q to quit.')
        if choice in ('1', '2', '3'):
            return modes[int(choice) - 1].lower()
        else:
            print('Choose a number from 1 to 3.', flush=True)


def main():
    tty, workspace, log_path = sys.argv[1:4]
    # ROS launch pipes child stdio. Reattach all three file descriptors to the
    # launching terminal so the picker always uses its manual height adjustment.
    fd = os.open(tty, os.O_RDWR | os.O_NOCTTY)
    try:
        for stream in (0, 1, 2):
            os.dup2(fd, stream)
    finally:
        os.close(fd)
    if not sys.stdin.isatty():
        raise RuntimeError('An operator terminal is required to select gameplay.')

    def interrupt(signum, frame):
        # Repeated interrupts must leave time for the active round to stop the
        # controller, restore pickup speed, and close the bag before driver teardown.
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        raise KeyboardInterrupt

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)

    with ExitStack() as cleanup:
        ros_home = Path(os.environ.get('ROS_HOME', '~/.ros')).expanduser()
        ros_home.mkdir(parents=True, exist_ok=True)
        lock = cleanup.enter_context(open(ros_home / f"station-{os.environ.get('ROS_DOMAIN_ID', '0')}.lock", 'a'))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('A guided station is already running in this ROS domain.') from None
        log = cleanup.enter_context(open(log_path, 'a', encoding='utf-8'))
        guide(Station(cleanup, log), Path(workspace), gameplay_only='--gameplay-only' in sys.argv[4:])


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print('\nStation session ended.', flush=True)
    except (RuntimeError, OSError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
