"""Jog an already-held upright striker vertically at its present position."""

import argparse
import math
from pathlib import Path
import sys
import time

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
from rclpy.utilities import remove_ros_args

from ur7e import grip_store, play_box
from ur7e.constants import UR_JOINT_NAMES
from ur7e.moveit_interface import MoveItArm, spin_in_background
from ur7e.pick_math import quat_angle, tool_offset_to_base
from ur7e.safety import WorkspaceLimits


def jog_delta(command):
    parts = command.lower().split()
    if len(parts) != 2 or parts[0] not in ('u', 'd'):
        raise ValueError('Use u 2 or d 2 for a 2 mm jog.')
    mm = float(parts[1])
    if not 0 < mm <= 10:
        raise ValueError('Enter a positive step up to 10 mm.')
    return mm / 1000 if parts[0] == 'u' else -mm / 1000


def height_reference(path, max_age, wrist_z, table_height, min_bottom):
    """Return bottom-minus-wrist offset and the lowest allowed wrist Z."""
    saved = None
    try:
        grip = grip_store.load(path, max_age, required=('play_wrist_z', 'striker_bottom_height'))
        saved = float(grip['striker_bottom_height']) - float(grip['play_wrist_z'])
    except (RuntimeError, ValueError, TypeError, OSError) as error:
        print(f'Saved grip reference unavailable ({error}).')
    prompt = 'Enter the measured gap from striker bottom to playing surface in mm (0 at contact)'
    if saved is not None and math.isfinite(saved):
        prompt += ', or press Enter if still holding the same grip as the saved placement'
    while True:
        answer = input(prompt + ', q to quit: ').strip().lower()
        if answer == 'q':
            raise EOFError
        if not answer and saved is not None and math.isfinite(saved):
            floor = float(grip.get('min_wrist_z', min_bottom - saved))
            if not math.isfinite(floor):
                raise ValueError('Invalid saved wrist floor')
            return saved, max(floor, min_bottom - saved)
        try:
            gap = float(answer)
        except ValueError:
            continue
        if math.isfinite(gap) and gap >= 0:
            contact_z = wrist_z - gap / 1000
            offset = table_height - contact_z
            return offset, max(contact_z, min_bottom - offset)


def adjust(node, arm):
    def param(name, default):
        return node.declare_parameter(name, default).value

    path = param('play_height_file', grip_store.DEFAULT_PATH)
    max_age = param('play_height_max_age_h', 6.)
    min_bottom = param('place.min_bottom_height', .069)
    table_height = param('place.table_height', .066)
    rotation = math.radians(param('play.max_rotation_deg', 1.))
    speed = param('pick.slow_speed', .02)
    if not (all(map(math.isfinite, (min_bottom, table_height, rotation, speed))) and speed > 0 and rotation > 0):
        raise ValueError('Invalid height adjustment settings')
    box = play_box.from_params(lambda name: param(name, 0.))
    if box is None:
        raise ValueError('Configure the measured play box first.')
    registration = param('table_registration', 'table_to_base_live.yaml')
    region = play_box.box_in_base(box, *play_box.load_registration(registration))
    if not arm.wait_until_ready() or not arm.trajectory_controller_active():
        raise RuntimeError('Start the lab driver and MoveIt with the trajectory controller active.')

    def fresh_state():
        js = arm.joint_state()
        if js is None:
            return None
        age = node.get_clock().now().nanoseconds - (js.header.stamp.sec * 10**9 + js.header.stamp.nanosec)
        return js if 0 <= age <= 250_000_000 else None

    def ready():
        names = node.get_node_names()
        return (rclpy.ok() and 0 < (arm.speed_scaling() or 0) <= .201 and fresh_state() is not None
                and names.count('adjust_height') == 1
                and not set(names).intersection(('arm_controller_node', 'pick_striker', 'slide_y', 'home_arm', 'move_to_point')))

    def pose():
        until = time.monotonic() + 2.
        while time.monotonic() < until and rclpy.ok():
            js = fresh_state() if ready() else None
            speeds = dict(zip(js.name, js.velocity)) if js is not None else {}
            if all(abs(speeds.get(name, math.inf)) <= .015 for name in UR_JOINT_NAMES):
                p = arm.current_wrist_pose()
                if p is not None:
                    q = p.orientation
                    return p.position, (q.x, q.y, q.z, q.w)
            time.sleep(.02)
        raise RuntimeError('Need a stationary arm, fresh feedback, pickup speed at or below 20%, and other motion commands stopped.')

    start, quat = pose()
    if not math.isclose(math.hypot(*quat), 1., abs_tol=.001) or 2*(quat[0]**2 + quat[1]**2)-1 < math.cos(rotation):
        raise ValueError('Hold the striker upright before adjusting height.')
    dx, dy = tool_offset_to_base(quat, param('pick.center_offset_x', 0.), param('pick.center_offset_y', 0.))
    offset, floor = height_reference(path, max_age, start.z, table_height, min_bottom)
    arm.limits = WorkspaceLimits(start.x - .001, start.x + .001, start.y - .001, start.y + .001,
                                 floor, tuple((x + dx, y + dy) for x, y in region))
    expected_z = start.z
    while True:
        pos, q = pose()
        ok, why = arm.limits.check(pos.x, pos.y, pos.z)
        if not ok or quat_angle(q, quat) > rotation or abs(pos.z - expected_z) > .001:
            raise RuntimeError(f'Wrist outside the expected adjustment pose ({why}).')
        cmd = input(f'Wrist Z {pos.z:.4f} m. u/d mm, Enter to save, q to quit: ').strip().lower()
        if cmd == 'q':
            return
        measured, q = pose()
        if math.dist((pos.x, pos.y, pos.z), (measured.x, measured.y, measured.z)) > .0005 or quat_angle(q, quat) > rotation:
            raise RuntimeError('Wrist moved while waiting for input. Restart from the current position.')
        if not cmd:
            if not arm.limits.is_safe(measured.x, measured.y, measured.z):
                raise RuntimeError('Measured pose outside the allowed adjustment area.')
            try:
                center = grip_store.load(path, max_age).get('crease_center_table')
            except (RuntimeError, ValueError, TypeError, OSError):
                center = None
            saved = grip_store.save(dict(play_wrist_z=measured.z, place_x=measured.x, place_y=measured.y,
                                         wrist_quat_xyzw=list(q), striker_bottom_height=measured.z + offset,
                                         min_wrist_z=floor, crease_center_table=center),
                                    path, header='# Measured by adjust_height for the current striker grip.\n')
            print(f'Saved wrist Z {measured.z:.4f} m to {saved}.')
            return
        try:
            delta = jog_delta(cmd)
        except ValueError as error:
            print(error)
            continue
        target = measured.z + delta
        if target < arm.limits.z_min:
            print('Refused: below the configured striker bottom floor.')
            continue
        traj, why = arm.plan_tool_to(start.x, start.y, target, quat, 0., joint_fallback=False, guard=ready)
        if traj is None:
            raise RuntimeError(why)
        arm.slow_down(traj, abs(delta) / speed)
        ok, why = arm.check_trajectory(traj, 0., quat=quat, max_rotation=rotation, guard=ready,
                                       footprint=lambda p: min(measured.z, target)-.0005 <= p[2] <= max(measured.z, target)+.0005)
        if not ok:
            raise RuntimeError(why)
        if not arm.execute(traj, guard=ready):
            raise RuntimeError('Height jog stopped. Check arm feedback.')
        expected_z = target


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(remove_ros_args(sys.argv if args is None else args)[1:])
    if not sys.stdin.isatty():
        parser.exit(1, 'Run adjust_height in an interactive terminal.\n')
    config = Path(get_package_share_directory('ur7e')) / 'config/ur7e.yaml'
    rclpy.init(args=['--ros-args', '--params-file', str(config), '--', *(sys.argv[1:] if args is None else args)])
    node = Node('adjust_height')
    arm = MoveItArm(node)
    executor, _ = spin_in_background(node)
    try:
        adjust(node, arm)
    except (EOFError, KeyboardInterrupt):
        pass
    except (RuntimeError, ValueError, OSError, KeyError) as error:
        node.get_logger().error(str(error))
        raise SystemExit(1) from error
    finally:
        arm.cancel()
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
