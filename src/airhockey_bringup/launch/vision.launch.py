"""Start calibrated overhead capture (USB webcam, 1920x1080) and puck tracking on the lab PC.

    ros2 launch airhockey_bringup vision.launch.py table_config:=$PWD/table_live.yaml \
        camera_pose_path:=$PWD/src/vision/calibration/camera_pose.yaml

intrinsics_path defaults to the lens calibration installed with the vision package.
The webcam debug image also shows the robot's play box, as published by ur7e
play_box_markers (the same markers RViz draws over the RealSense image).
auto_calibrate:=true (default) re-measures the webcam pose from the two table tags every
second while tracking, so a bumped webcam doesn't need a manual recalibration.
rviz:=true also opens RViz with the webcam debug image and the puck marker (fixed frame table).
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


CONFIG = Path(__file__).resolve().parent.parent / 'config'


def generate_launch_description():
    table = LaunchConfiguration('table_config')
    vision = LaunchConfiguration('vision_config')
    calibration = {name: ParameterValue(LaunchConfiguration(name), value_type=str)
                   for name in ('intrinsics_path', 'camera_pose_path')}
    publish_images = ParameterValue(LaunchConfiguration('record_images'), value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument('table_config', default_value=str(CONFIG / 'table.yaml')),
        DeclareLaunchArgument('vision_config', default_value=str(CONFIG / 'vision.yaml')),
        DeclareLaunchArgument('camera_config', default_value=str(CONFIG / 'camera.yaml')),
        DeclareLaunchArgument('intrinsics_path', default_value=str(
            Path(get_package_share_directory('vision')) / 'calibration' / 'intrinsics.yaml')),
        DeclareLaunchArgument('camera_pose_path'),
        DeclareLaunchArgument('record_images', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('auto_calibrate', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('tracking_enabled', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('rviz', default_value='false', choices=['true', 'false']),
        Node(package='vision', executable='calibration_node',
             condition=UnlessCondition(LaunchConfiguration('auto_calibrate')),
             parameters=[table, vision, calibration],
             output='screen'),
        Node(package='vision', executable='puck_tracker_node',
             parameters=[table, vision, LaunchConfiguration('camera_config'), calibration,
                         {'camera.publish_images': publish_images,
                          'tracking_enabled': ParameterValue(LaunchConfiguration('tracking_enabled'), value_type=bool),
                          'auto_calibration.enabled': ParameterValue(
                              LaunchConfiguration('auto_calibrate'), value_type=bool)}],
             output='screen'),
        Node(package='rviz2', executable='rviz2', name='vision_rviz',
             arguments=['-d', str(CONFIG / 'vision.rviz')],
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ])
