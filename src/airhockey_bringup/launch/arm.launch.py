"""Publish the measured table registration, pick and place, then start play."""

import math
from pathlib import Path
import time

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription, LogInfo
from launch.actions import OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import yaml


CONFIG = Path(__file__).resolve().parent.parent / 'config'


def load_registration(path, max_error):
    transform = yaml.safe_load(Path(path).expanduser().read_text(encoding='utf-8'))
    if not isinstance(transform, dict):
        raise ValueError('table registration must be a measured transform mapping')
    translation, rotation = transform.get('translation', []), transform.get('rotation_xyzw', [])
    rms, maximum = transform.get('fit_residual'), transform.get('max_residual')
    if (transform.get('parent_frame') != 'base_link' or transform.get('child_frame') != 'table' or
            len(translation) != 3 or len(rotation) != 4 or
            not all(math.isfinite(v) for v in (*translation, *rotation)) or
            not math.isclose(math.hypot(*rotation), 1.0, abs_tol=1e-5) or
            rms is None or maximum is None or not 0 <= rms <= maximum <= max_error):
        raise ValueError('fit a measured base_link to table transform before starting the arm')
    return translation, rotation


def start_arm(context):
    arm_config = LaunchConfiguration('arm_config').perform(context)
    if not arm_config:
        raise ValueError('supply arm_config with measured play bounds')
    arm_config = str(Path(arm_config).expanduser().resolve())
    data = yaml.safe_load(Path(arm_config).read_text(encoding='utf-8'))
    params = data['/**']['ros__parameters']
    # The striker limits: play_box (TABLE frame, preferred) or play.x/y (base_link).
    box = params.get('play_box') or params['play']
    xmin, xmax, ymin, ymax = (float(box[k]) for k in ('x_min', 'x_max', 'y_min', 'y_max'))
    if not (all(map(math.isfinite, (xmin, xmax, ymin, ymax))) and xmin < xmax and ymin < ymax):
        raise ValueError('set play_box (table frame) or play.x_min/x_max/y_min/y_max (base_link)')
    max_error = float(LaunchConfiguration('max_registration_error').perform(context))
    if not 0 < max_error < math.inf:
        raise ValueError('max_registration_error must be positive and finite')
    registration = str(Path(LaunchConfiguration('table_registration').perform(context))
                       .expanduser().resolve())
    load_registration(registration, max_error)   # a valid previous one must exist
    setup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(Path(get_package_share_directory('ur7e')) /
                                          'launch' / 'pick.launch.py')),
        launch_arguments={'config': arm_config, 'table_registration': registration,
                          'launch_rviz': LaunchConfiguration('launch_rviz'),
                          'start_moveit': LaunchConfiguration('start_moveit')}.items())
    grip_path = data['/**']['ros__parameters'].get('play_height_file',
                                                  '~/.ros/airhockey/striker_grip.yaml')
    started = time.time()
    pick = Node(package='ur7e', executable='pick_striker', arguments=['--yes', '--place', '--no-tune'],   # no keyboard here: fixed height
                # re-measures the table from the tags at the home pose and rewrites the
                # registration; play_box_markers and the detector follow the file
                parameters=[arm_config, {'play_height_file': grip_path,
                                         'table_registration': registration}],
                output='screen', emulate_tty=True)
    controller = Node(
        package='ur7e', executable='arm_controller_node',
        parameters=[arm_config, LaunchConfiguration('table_config'),
                    {'table_registration': registration,
                     'play.strike_enabled': LaunchConfiguration('enable_strike').perform(context) == 'true',
                     'min_grip_unix': started}],
        output='screen')

    def after_pick(event, launch_context):
        if launch_context.is_shutdown:
            return []
        if event.returncode == 0:
            return [controller]
        return [LogInfo(msg=f'Automatic pick and placement failed ({event.returncode}).'),
                EmitEvent(event=Shutdown(reason='striker startup failed'))]

    # Publishes base_link -> table from the registration file, and again whenever the pick
    # re-measures it.
    box_markers = Node(package='ur7e', executable='play_box_markers',
                       parameters=[arm_config, {'table_registration': registration}],
                       output='screen')
    return [box_markers, setup, RegisterEventHandler(OnProcessExit(target_action=pick, on_exit=after_pick)),
            pick]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('table_config', default_value=str(CONFIG / 'table.yaml')),
        DeclareLaunchArgument('table_registration', default_value='table_to_base_live.yaml'),
        DeclareLaunchArgument('arm_config', default_value=''),
        DeclareLaunchArgument('max_registration_error', default_value='0.01'),
        DeclareLaunchArgument('enable_strike', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('launch_rviz', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('start_moveit', default_value='true', choices=['true', 'false']),
        OpaqueFunction(function=start_arm),
    ])
