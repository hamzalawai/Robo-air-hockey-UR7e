"""One-shot CLI: move the paddle to a point in base_link, then exit.

    ros2 run ur7e move_to_point X Y Z [--joint] \
        --ros-args --params-file install/ur7e/share/ur7e/config/ur7e.yaml

X Y Z = paddle-bottom position in meters, base_link frame. The goal is REJECTED
(not clamped) if it is outside the safety box in config/ur7e.yaml.
``--joint`` skips the straight-line Cartesian plan and uses IK + joint planning.

Requires ur_robot_driver + MoveIt running (``ros2 launch ur7e ur7e.launch.py``).
"""

import argparse
import sys

import rclpy
from rclpy.node import Node
from rclpy.utilities import remove_ros_args

from ur7e.moveit_interface import MoveItArm, spin_in_background


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('x', type=float)
    parser.add_argument('y', type=float)
    parser.add_argument('z', type=float)
    parser.add_argument('--joint', action='store_true', help='joint-space plan instead of straight line')
    cli = parser.parse_args(remove_ros_args(args if args is not None else sys.argv)[1:])

    rclpy.init(args=args)
    node = Node('move_to_point')
    arm = MoveItArm(node)
    executor, _ = spin_in_background(node)
    log = node.get_logger()
    ok = False
    try:
        log.info(f'Safety limits: {arm.limits}')
        if arm.wait_until_ready():
            arm.activate_trajectory_controller()
            log.info(f'Moving paddle to ({cli.x:.3f}, {cli.y:.3f}, {cli.z:.3f}) in base_link')
            ok, msg = arm.move_paddle_to(cli.x, cli.y, cli.z, cartesian=not cli.joint)
            (log.info if ok else log.error)(msg)
    except KeyboardInterrupt:
        arm.cancel()
    finally:
        node.destroy_node()
        MoveItArm.shutdown(executor)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
