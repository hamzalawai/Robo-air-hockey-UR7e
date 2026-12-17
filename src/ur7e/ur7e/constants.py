"""Names shared by every file in this package (match the lab 5/7 setup)."""

# Standard UR kinematic order. /joint_states does NOT publish in this order and
# may contain extra joints, so always index joint states BY NAME.
UR_JOINT_NAMES = [
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_1_joint',
    'wrist_2_joint',
    'wrist_3_joint',
]

PLANNING_GROUP = 'ur_manipulator'      # MoveIt group from ur_moveit_config
BASE_FRAME = 'base_link'
IK_LINK = 'wrist_3_link'               # same IK link as lab 7; paddle hangs below it
TABLE_FRAME = 'table'                  # published by airhockey_bringup (static TF)

# wrist_3_link orientation with the tool axis pointing straight DOWN (lab 5/7 value)
PADDLE_DOWN_QUAT_XYZW = (0.0, 1.0, 0.0, 0.0)

# ROS interfaces provided by MoveIt (move_group) and ur_robot_driver
IK_SERVICE = '/compute_ik'
FK_SERVICE = '/compute_fk'
PLAN_SERVICE = '/plan_kinematic_path'
CARTESIAN_SERVICE = '/compute_cartesian_path'
SWITCH_CONTROLLER_SERVICE = '/controller_manager/switch_controller'
TRAJECTORY_ACTION = '/scaled_joint_trajectory_controller/follow_joint_trajectory'
SPEED_SCALING_TOPIC = '/speed_scaling_state_broadcaster/speed_scaling'  # pendant slider, percent

TRAJECTORY_CONTROLLER = 'scaled_joint_trajectory_controller'
OTHER_CONTROLLERS = [                   # deactivated at startup (same as lab 5)
    'freedrive_mode_controller',
    'forward_position_controller',
    'forward_velocity_controller',
]

# Lab 3 "tuck" pose, re-ordered into UR_JOINT_NAMES order. Placeholder home pose
# until we pick one with the paddle at the center of our goal.
LAB_TUCK_POSITIONS = [4.7296, -1.8401, -1.4291, -1.4021, 1.5817, -3.1329]

# Wrist RealSense (used only at startup to find and pick up the striker).
# Its pose on the wrist is a static TF wrist_3_link -> camera_depth_optical_frame,
# published by launch/pick.launch.py (values from our lab 5 static_tf_transform.py).
WRIST_CLOUD_TOPIC = '/camera/camera/depth/color/points'
WRIST_CAMERA_FRAME = 'camera_depth_optical_frame'
