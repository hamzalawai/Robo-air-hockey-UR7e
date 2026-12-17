"""Start the vendor MoveIt configuration with the same UR7e calibration as the lab driver."""

import os
from pathlib import Path
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnShutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
import xacro


def setup(context):
    vendor = Path(get_package_share_directory('ur_moveit_config')) / 'launch/ur_moveit.launch.py'
    args = {'ur_type': 'ur7e'}
    actions = []
    robot = os.getenv('EE106_UR_ROBOT_NAME')
    if robot:
        calibration = Path(get_package_share_directory('ur7e_utils')) / 'calibration' / f'{robot}_calibration.yaml'
        model = Path(get_package_share_directory('ur_description')) / 'urdf/ur.urdf.xacro'
        # Humble's vendor launch hardcodes default_kinematics.yaml. Its description_file
        # argument also accepts an absolute, already expanded URDF.
        doc = xacro.process_file(str(model), mappings={
            'name': 'ur', 'ur_type': 'ur7e', 'kinematics_params': str(calibration),
            'safety_limits': LaunchConfiguration('safety_limits', default='true').perform(context),
            'safety_pos_margin': LaunchConfiguration('safety_pos_margin', default='0.15').perform(context),
            'safety_k_position': LaunchConfiguration('safety_k_position', default='20').perform(context),
            'script_filename': 'ros_control.urscript', 'input_recipe_filename': 'rtde_input_recipe.txt',
            'output_recipe_filename': 'rtde_output_recipe.txt',
        })
        temp = tempfile.TemporaryDirectory(prefix='airhockey-ur-model-')
        path = Path(temp.name) / 'station.urdf'
        path.write_text(doc.toxml())
        args['description_file'] = str(path)
        actions.append(RegisterEventHandler(OnShutdown(on_shutdown=[
            OpaqueFunction(function=lambda context: temp.cleanup())])))
    actions.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(str(vendor)),
                                            launch_arguments=args.items()))
    return actions


def generate_launch_description():
    return LaunchDescription([OpaqueFunction(function=setup)])
