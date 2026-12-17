"""One-shot CLI: move the arm to a saved joint pose, then exit.

    ros2 run ur7e home_arm      --ros-args --params-file install/ur7e/share/ur7e/config/ur7e.yaml
    ros2 run ur7e home_arm tuck --ros-args --params-file install/ur7e/share/ur7e/config/ur7e.yaml

home (default) = ``home_joint_positions``, tuck = ``tuck_joint_positions``
(both in config/ur7e.yaml, UR_JOINT_NAMES order).
The planned path is FK-checked against the safety box only where the tool moves
DOWN (rising and level parts are not checked), and x/y are not checked above
``home.xy_free_above``.
"""

import contextlib
import dataclasses
import sys

import rclpy
from rclpy.utilities import remove_ros_args
from rclpy.node import Node

from ur7e import constants as C
from ur7e.moveit_interface import MoveItArm, spin_in_background
from ur7e.safety import WorkspaceLimits


def homing_limits(node, base: WorkspaceLimits) -> WorkspaceLimits:
    """``base`` with x/y unchecked above ``home.xy_free_above`` (for transit moves to a
    saved pose high over the table). Shared by home_arm and pick_striker."""
    if not node.has_parameter('home.xy_free_above'):
        node.declare_parameter('home.xy_free_above', 0.25)
    free = float(node.get_parameter('home.xy_free_above').value)
    return dataclasses.replace(base, xy_free_above=free) if free > base.z_min else base


@contextlib.contextmanager
def homing(arm: MoveItArm, node):
    """Within this block, ``arm`` safety-checks only the DESCENDING parts of a path, with
    x/y off above ``home.xy_free_above``. For moves to a saved pose (home_arm, the
    start of pick_striker); the normal check is restored afterwards."""
    limits, flag = arm.limits, arm.check_descending_only
    arm.limits, arm.check_descending_only = homing_limits(node, limits), True
    try:
        yield arm
    finally:
        arm.limits, arm.check_descending_only = limits, flag


def saved_pose(node, pose: str = 'home'):
    """Joint positions (UR_JOINT_NAMES order) of the ``<pose>_joint_positions`` parameter."""
    name = f'{pose}_joint_positions'
    if not node.has_parameter(name):
        node.declare_parameter(name, C.LAB_TUCK_POSITIONS)
    q = [float(v) for v in node.get_parameter(name).value]
    if len(q) != len(C.UR_JOINT_NAMES):
        raise ValueError(f'{name} needs {len(C.UR_JOINT_NAMES)} values, got {len(q)}')
    return q


def main(args=None):
    cli = remove_ros_args(sys.argv if args is None else args)[1:]
    pose = cli[0] if cli else 'home'
    if pose not in ('home', 'tuck'):
        print(f'unknown pose {pose!r}: use "home" (default) or "tuck"', file=sys.stderr)
        sys.exit(2)
    rclpy.init(args=args)
    node = Node('home_arm')
    home = saved_pose(node, pose)
    arm = MoveItArm(node)
    executor, spin_thread = spin_in_background(node)
    log = node.get_logger()
    ok = False
    try:
        if arm.wait_until_ready():
            arm.activate_trajectory_controller()
            log.info(f'Moving to {pose} pose {home} (safety-checked only where it moves down)')
            with homing(arm, node):
                ok, msg = arm.move_to_joints(C.UR_JOINT_NAMES, home)
            (log.info if ok else log.error)(msg)
    except KeyboardInterrupt:
        arm.cancel()
    finally:
        executor.shutdown()
        spin_thread.join()
        node.destroy_node()
        rclpy.try_shutdown()
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
