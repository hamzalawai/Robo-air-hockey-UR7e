"""Start the interactive station workflow from a sourced terminal at the repo root."""

import os
from pathlib import Path
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction
from launch.events import Shutdown
from launch.logging import launch_config
from launch.substitutions import LaunchConfiguration
from ament_index_python.packages import get_package_share_directory


def start(context):
    if not sys.stdin.isatty():
        raise RuntimeError('Run the station launch in an interactive terminal to select gameplay.')
    workspace = Path(LaunchConfiguration('workspace').perform(context)).expanduser().resolve()
    guide = Path(get_package_share_directory('airhockey_bringup')) / 'scripts' / 'station.py'
    gameplay_only = LaunchConfiguration('gameplay_only').perform(context) == 'true'

    def finished(event, ctx):
        if ctx.is_shutdown:
            return []
        if event.returncode:
            raise RuntimeError(f'Station stopped with exit code {event.returncode}. See the operator terminal.')
        return [EmitEvent(event=Shutdown(reason='station session ended'))]

    return [ExecuteProcess(
        cmd=[sys.executable, str(guide), os.ttyname(sys.stdin.fileno()), str(workspace),
             str(Path(launch_config.log_dir) / 'station-setup.log'),
             *(['--gameplay-only'] if gameplay_only else [])],
        output='screen', on_exit=finished, sigterm_timeout='90',
    )]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('workspace', default_value=os.getcwd(), description='Air hockey repository root'),
        DeclareLaunchArgument('gameplay_only', default_value='false', choices=['true', 'false'],
                              description='Go straight to gameplay with an already held striker'),
        OpaqueFunction(function=start),
    ])
