"""Startup pick-up: wrist RealSense + wrist->camera TF + striker detector (+ MoveIt).

Prerequisite: `ros2 run ur7e_utils enable_comms` is running (UR driver + gripper).

    ros2 launch ur7e pick.launch.py                       # everything, with RViz
    ros2 launch ur7e pick.launch.py rviz_view:=moveit      # MoveIt planning panel
    ros2 launch ur7e pick.launch.py start_moveit:=false   # camera + detector only (tuning)
then, in another terminal:
    ros2 run ur7e pick_striker --dry-run --ros-args --params-file install/ur7e/share/ur7e/config/ur7e.yaml

Camera TF: the cam_* arguments are wrist_3_link -> camera_depth_optical_frame, from our
lab 5 static_tf_transform.py (-0.025, 0.13, 0.0, no rotation). wrist_camera_tf adds the
tilt correction measured from the table tags at every start (table_to_base_aruco).
They are published as wrist_3_link -> camera_link (same depth-frame pose: on the RealSense,
camera_link is the depth frame and depth_optical is only rotated by rpy(-90, 0, -90) deg),
and the RealSense publishes its own camera_link -> depth / colour frames (publish_tf:=true)
with the factory depth->colour extrinsics. So both camera_depth_optical_frame (striker
detector) and camera_color_optical_frame (vision table_to_base_aruco) are in the TF tree.
"""

import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

# camera_link -> depth optical rotation and the composition live in the node that
# publishes the wrist camera TF (with the tag correction); re-exported for the tests.
from ur7e.wrist_camera_tf import LINK_TO_DEPTH_OPTICAL_XYZW, quat_mul, wrist_to_camera_link  # noqa: E402,F401


def wrist_camera_tf(context):
    """wrist_3_link -> camera_link from the cam_* arguments, plus the rotation that
    table_to_base_aruco measures from the tags at every start (republished when it changes)."""
    v = {'cam_' + k: float(LaunchConfiguration('cam_' + k).perform(context))
         for k in ('x', 'y', 'z', 'qx', 'qy', 'qz', 'qw')}
    return [Node(package='ur7e', executable='wrist_camera_tf', name='wrist_camera_tf',
                 parameters=[v], output='screen')]


def launch_moveit(context):
    show_rviz = IfCondition(LaunchConfiguration('launch_rviz')).evaluate(context)
    station_view = LaunchConfiguration('rviz_view').perform(context) == 'station'
    moveit = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('ur7e'), 'launch', 'station_moveit.launch.py')),
        launch_arguments={'ur_type': 'ur7e',
                          'launch_rviz': 'true' if show_rviz and not station_view else 'false'}.items(),
    )
    if show_rviz and station_view:
        layout = os.path.join(get_package_share_directory('ur7e'), 'config', 'station_view.rviz')
        return [moveit, Node(package='rviz2', executable='rviz2', name='station_view',
                             arguments=['-d', layout], output='screen',
                             additional_env={'LIBGL_ALWAYS_SOFTWARE': '1'})]
    return [moveit]


def generate_launch_description():
    default_config = os.path.join(get_package_share_directory('ur7e'), 'config', 'ur7e.yaml')
    config = LaunchConfiguration('config')

    realsense = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py')),
        launch_arguments={
            'pointcloud.enable': 'true',
            'rgb_camera.color_profile': '1920x1080x30',   # same as lab 5
            'publish_tf': 'true',      # camera_link -> depth / colour frames (factory extrinsics)
            'serial_no': LaunchConfiguration('serial_no'),
        }.items(),
        condition=IfCondition(LaunchConfiguration('start_camera')),
    )


    detector = Node(
        package='ur7e', executable='striker_detector_node', name='striker_detector',
        condition=IfCondition(LaunchConfiguration('start_detector')),
        parameters=[config, {'table_registration': ParameterValue(
            LaunchConfiguration('table_registration'), value_type=str)}], output='screen',
    )

    # Hand-measured mounting (lab 5): no rotation. The small tilt of the real mounting is
    # measured from the table tags at every start (table_to_base_aruco) and added by
    # wrist_camera_tf from ~/.ros/airhockey/wrist_camera_correction.yaml.
    defaults = {'x': '-0.025', 'y': '0.13', 'z': '0.0', 'qx': '0.0', 'qy': '0.0', 'qz': '0.0', 'qw': '1.0'}
    return LaunchDescription(
        [DeclareLaunchArgument('cam_' + k, default_value=v) for k, v in defaults.items()] + [
            DeclareLaunchArgument('config', default_value=default_config),
            DeclareLaunchArgument('start_camera', default_value='true'),
            DeclareLaunchArgument('start_detector', default_value='true', choices=['true', 'false']),
            # '' = the connected RealSense (the driver only opens RealSense devices, never the
            # USB webcam). Pin one if a station has two, e.g. serial_no:="'909512070142'" (ours).
            DeclareLaunchArgument('serial_no', default_value="''",
                                  description="wrist RealSense serial (quoted); '' = first found"),
            DeclareLaunchArgument('start_moveit', default_value='true'),
            DeclareLaunchArgument('launch_rviz', default_value='true'),
            DeclareLaunchArgument('rviz_view', default_value='station', choices=['station', 'moveit']),
            # base_link -> table, so the detector only accepts the semicircle at the robot's
            # end (inside the play box). Default: table_to_base_live.yaml where you launch.
            DeclareLaunchArgument('table_registration', default_value=(
                os.path.abspath('table_to_base_live.yaml')
                if os.path.isfile('table_to_base_live.yaml') else '')),
            realsense,
            OpaqueFunction(function=wrist_camera_tf),
            detector,
            OpaqueFunction(function=launch_moveit, condition=IfCondition(LaunchConfiguration('start_moveit'))),
        ])
