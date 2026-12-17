"""Enter the gameplay menu with the striker already held at playing height."""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, ThisLaunchFileDir


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('workspace', default_value=os.getcwd(), description='Air hockey repository root'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource([ThisLaunchFileDir(), '/station.launch.py']),
                                 launch_arguments={'gameplay_only': 'true',
                                                   'workspace': LaunchConfiguration('workspace')}.items()),
    ])
