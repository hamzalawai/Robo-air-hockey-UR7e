"""Bring up the arm side: MoveIt (move_group) + arm_controller_node.

Prerequisite (same as the labs): ur_robot_driver is already running and the
External Control program is playing on the pendant.

    ros2 launch ur7e ur7e.launch.py                       # MoveIt + RViz + controller node
    ros2 launch ur7e ur7e.launch.py launch_rviz:=false
    ros2 launch ur7e ur7e.launch.py start_controller:=false   # MoveIt only (for move_to_point / home_arm)
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default_config = os.path.join(get_package_share_directory('ur7e'), 'config', 'ur7e.yaml')
    config = LaunchConfiguration('config')

    launch_rviz = LaunchConfiguration('launch_rviz')
    start_moveit = LaunchConfiguration('start_moveit')
    start_controller = LaunchConfiguration('start_controller')

    moveit = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('ur_moveit_config'), 'launch', 'ur_moveit.launch.py')),
        launch_arguments={'ur_type': 'ur7e', 'launch_rviz': launch_rviz}.items(),
        condition=IfCondition(start_moveit),
    )

    arm_controller = Node(
        package='ur7e',
        executable='arm_controller_node',
        name='arm_controller_node',
        parameters=[config],
        output='screen',
        condition=IfCondition(start_controller),
    )

    return LaunchDescription([
        DeclareLaunchArgument('config', default_value=default_config),
        DeclareLaunchArgument('launch_rviz', default_value='true'),
        DeclareLaunchArgument('start_moveit', default_value='true'),
        DeclareLaunchArgument('start_controller', default_value='true'),
        moveit,
        arm_controller,
    ])
