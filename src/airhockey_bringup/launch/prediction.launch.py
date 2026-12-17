"""Prediction nodes, optionally isolated from live hardware and driven by synthetic shots."""

from pathlib import Path
import yaml
from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


CONFIG = Path(__file__).resolve().parent.parent / 'config'


def start_prediction(context):
    demo = LaunchConfiguration('demo').perform(context) == 'true'
    strike = LaunchConfiguration('enable_strike').perform(context) == 'true'
    require_arm = not demo and LaunchConfiguration('require_arm').perform(context) == 'true'
    table = LaunchConfiguration('table_config').perform(context)
    if not table:
        table = str(CONFIG / ('demo_table.yaml' if demo else 'table.yaml'))
    settings = LaunchConfiguration('prediction_config').perform(context)
    box_params = {}
    motion_params = {}
    if not demo:
        arm_config = LaunchConfiguration('arm_config').perform(context)
        arm_file = (Path(arm_config).expanduser() if arm_config else
                    Path(get_package_share_directory('ur7e')) / 'config/ur7e.yaml')
        arm = yaml.safe_load(arm_file.read_text())['/**']['ros__parameters']
        box = arm.get('play_box')
        play = arm.get('play', {})
        motion_params = {f'play.{key}': float(play[key]) for key in ('max_speed', 'strike_timing_tolerance')
                         if key in play}
        if box and any(box.values()):
            box_params = {f'play_box.{key}': float(box[key]) for key in ('x_min', 'x_max', 'y_min', 'y_max')}
            box_params['play_box.goal_corner_cut'] = float(box.get('goal_corner_cut', 0.))
            box_params['use_play_box'] = True
    outputs = ('/prediction/goal_crossing', '/prediction/box_crossing',
               '/prediction/strike_window', '/prediction/paddle_target', '/ur7e/rejected_strike',
               '/ur7e/completed_strike')
    if demo:
        topics = (*outputs, '/vision/puck_state', '/vision/table_calibration', '/vision/crease_center_table',
                  '/ur7e/arm_status', '/ur7e/play_travel_times')
        remappings = [(topic, '/airhockey_demo' + topic) for topic in topics]
    elif not require_arm:
        remappings = [(topic, '/airhockey_preview' + topic) for topic in outputs]
    else:
        remappings = []
    nodes = [
        Node(package='prediction', executable='trajectory_predictor_node',
             parameters=[table, settings, box_params], remappings=remappings, output='screen'),
        Node(package='prediction', executable='intercept_planner_node',
             parameters=[table, settings, box_params, motion_params, {'require_arm': require_arm, 'strike_enabled': strike}],
             remappings=remappings, output='screen'),
    ]
    if demo:
        nodes.append(Node(package='prediction', executable='demo_source',
                          parameters=[table], remappings=remappings, output='screen'))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('demo', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('require_arm', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('enable_strike', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('table_config', default_value=''),
        DeclareLaunchArgument('arm_config', default_value=''),
        DeclareLaunchArgument('prediction_config', default_value=str(CONFIG / 'prediction.yaml')),
        OpaqueFunction(function=start_prediction),
    ])
