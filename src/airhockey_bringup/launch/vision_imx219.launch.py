"""Lab PC: receive the puck track from the Jetson + IMX219 instead of tracking the USB webcam.

The IMX219 counterpart of vision.launch.py. The camera, detection and filter run on the
Jetson (src/vision/vision/jetson_tracker_imx219.py, started there by hand or by its systemd
service); this starts the PC end, puck_tracker_node_imx219, as node ``puck_tracker_node``.
It publishes the same topics as the webcam tracker, plus TF table -> overhead_camera and
/vision/table_calibration from the Jetson's camera pose, so no calibration_node is needed.

    ros2 launch airhockey_bringup vision_imx219.launch.py table_config:=$PWD/table_live.yaml
    ros2 launch airhockey_bringup vision_imx219.launch.py jetson_host:=10.0.0.42 rviz:=true

jetson_host: the Jetson's address (192.168.55.1 over the USB-C cable).
record_images:=true asks the Jetson for full frames on /vision/overhead/image_raw (JPEG).
The node is started with ``python3 -m`` so that vision/setup.py needs no new entry point.
"""

from pathlib import Path
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


CONFIG = Path(__file__).resolve().parent.parent / 'config'


def start_receiver(context):
    value = lambda name: LaunchConfiguration(name).perform(context)   # noqa: E731
    command = [sys.executable, '-m', 'vision.puck_tracker_node_imx219', '--ros-args']
    for path in (value('table_config'), value('camera_config')):
        command += ['--params-file', path]
    command += ['-p', f'camera.publish_images:={value("record_images")}']
    if value('jetson_host'):
        command += ['-p', f'link.jetson_host:={value("jetson_host")}']
    return [ExecuteProcess(cmd=command, name='puck_tracker_node_imx219', output='screen')]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('table_config', default_value=str(CONFIG / 'table.yaml')),
        DeclareLaunchArgument('camera_config', default_value=str(CONFIG / 'camera_imx219.yaml')),
        DeclareLaunchArgument('jetson_host', default_value='',
                              description="'' = link.jetson_host from camera_config (192.168.55.1)"),
        DeclareLaunchArgument('record_images', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('rviz', default_value='false', choices=['true', 'false']),
        OpaqueFunction(function=start_receiver),
        Node(package='rviz2', executable='rviz2', name='vision_rviz',
             arguments=['-d', str(CONFIG / 'vision.rviz')],
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ])
