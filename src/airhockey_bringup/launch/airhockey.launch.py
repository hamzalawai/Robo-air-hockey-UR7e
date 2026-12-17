"""Lab PC bring-up. Start the overhead webcam tracking separately with vision.launch.py."""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


HERE = Path(__file__).resolve().parent


def start_airhockey(context):
    demo = LaunchConfiguration('demo').perform(context)
    motion = LaunchConfiguration('enable_motion').perform(context)
    if demo == 'true' and motion == 'true':
        raise ValueError('the synthetic demo cannot be connected to the physical arm')
    table = LaunchConfiguration('table_config').perform(context)
    if not table:
        table = str(HERE.parent / 'config' / ('demo_table.yaml' if demo == 'true' else 'table.yaml'))
    strike = LaunchConfiguration('enable_strike').perform(context)
    actions = [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(HERE / 'prediction.launch.py')),
        launch_arguments={'demo': demo, 'table_config': table, 'enable_strike': strike,
                          'require_arm': motion, 'arm_config': LaunchConfiguration('arm_config'),
                          'prediction_config': LaunchConfiguration('prediction_config')}.items())]
    if motion == 'true':
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(HERE / 'arm.launch.py')),
            launch_arguments={
                'table_config': table, 'enable_strike': strike,
                'table_registration': LaunchConfiguration('table_registration'),
                'arm_config': LaunchConfiguration('arm_config'),
                'launch_rviz': LaunchConfiguration('launch_rviz'),
                'start_moveit': LaunchConfiguration('start_moveit'),
            }.items()))
    return actions


def generate_launch_description():
    config = HERE.parent / 'config'
    return LaunchDescription([
        DeclareLaunchArgument('demo', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('enable_motion', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('enable_strike', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('table_config', default_value=''),
        DeclareLaunchArgument('prediction_config', default_value=str(config / 'prediction.yaml')),
        # re-measured by the pick at every start (relative to where you launch: the repo root)
        DeclareLaunchArgument('table_registration', default_value='table_to_base_live.yaml'),
        DeclareLaunchArgument('arm_config', default_value=''),
        DeclareLaunchArgument('launch_rviz', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('start_moveit', default_value='true', choices=['true', 'false']),
        OpaqueFunction(function=start_airhockey),
    ])
