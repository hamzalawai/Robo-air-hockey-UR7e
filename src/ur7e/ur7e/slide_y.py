"""CLI: slide the held striker along base_link Y only. No rotation, no height change.

    CFG=install/ur7e/share/ur7e/config/ur7e.yaml
    ros2 run ur7e slide_y 0.62 --ros-args --params-file $CFG     # go to y = 0.62, then exit
    ros2 run ur7e slide_y --ros-args --params-file $CFG          # interactive
    ros2 run ur7e slide_y --sweep 0.67 0.70 --ros-args --params-file $CFG   # back and forth
          [--speed 0.05]  m/s along y (the pendant slider slows it further)
          [--cycles 10]   round trips, then stop (default: until Ctrl+C)

Interactive:  0.62 = go to y 0.62    +2 / -2 = step 2 cm    h = back to the place point
              q = quit

Start state: after ``pick_striker --place`` (striker held on the crease). x, the
height and the wrist orientation all come from that place
(~/.ros/airhockey/striker_grip.yaml) and stay EXACTLY as they are: only y changes.
Every move is a straight line and every trajectory point is FK-checked for
height (never lower than the play height) and rotation (max ``play.max_rotation_deg``).

Y limits: ``play.y_min`` / ``play.y_max`` (base_link, striker CENTER). Until you set
them, it stays within ``play.unset_y_range`` (3 cm) of the place point. To set them,
free drive the striker against each side wall, read y with
``ros2 run tf2_ros tf2_echo base_link wrist_3_link``, and move each value inward by
the striker radius (2.75 cm) + clearance.
Run it with arm_controller_node STOPPED (both would command the arm).
"""

import argparse
import math
import sys

import rclpy
from rclpy.node import Node
from rclpy.utilities import remove_ros_args

from ur7e import grip_store
from ur7e.moveit_interface import MoveItArm, spin_in_background
from ur7e.safety import WorkspaceLimits

PARAMS = {
    'play.y_min': -1.0,              # m, base_link; -1 / 1 = not set yet
    'play.y_max': 1.0,
    'play.unset_y_range': 0.03,      # m around the place point while y_min/y_max aren't set
    'play.max_rotation_deg': 1.0,
    'play.height_tolerance': 0.0005, # m, FK numerics only
    'play_height_file': grip_store.DEFAULT_PATH,
    'play_height_max_age_h': 6.0,
}


def main(args=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('y', type=float, nargs='?', help='target y (base_link, m); omit = interactive')
    ap.add_argument('--sweep', type=float, nargs=2, metavar=('Y1', 'Y2'),
                    help='go back and forth between Y1 and Y2 until Ctrl+C (or --cycles)')
    ap.add_argument('--speed', type=float, default=0.05, help='m/s for --sweep (default 0.05)')
    ap.add_argument('--cycles', type=int, default=0, help='round trips for --sweep (0 = forever)')
    cli = ap.parse_args(remove_ros_args(args if args is not None else sys.argv)[1:])

    rclpy.init(args=args)
    node = Node('slide_y')
    for k, v in PARAMS.items():
        node.declare_parameter(k, v)
    P = {k: node.get_parameter(k).value for k in PARAMS}
    log = node.get_logger()
    try:
        grip = grip_store.load(P['play_height_file'], P['play_height_max_age_h'])
    except RuntimeError as e:
        log.error(str(e))
        rclpy.shutdown()
        sys.exit(1)
    x0, y0 = float(grip['place_x']), float(grip['place_y'])
    wz = float(grip['play_wrist_z'])
    quat = tuple(float(v) for v in grip['wrist_quat_xyzw'])
    if P['play.y_min'] <= -1.0 or P['play.y_max'] >= 1.0:
        y_lo, y_hi = y0 - P['play.unset_y_range'], y0 + P['play.unset_y_range']
        log.warn(f'play.y_min/y_max not set: staying within +/-{P["play.unset_y_range"] * 100:.0f}'
                 f' cm of the place point (y {y_lo:.3f}..{y_hi:.3f})')
    else:
        y_lo, y_hi = P['play.y_min'], P['play.y_max']

    # tool_length 0: we command the wrist itself. x is pinned (+/- 1 mm), height floor =
    # the play height, y within the limits.
    limits = WorkspaceLimits(x0 - 0.001, x0 + 0.001, y_lo, y_hi,
                             z_min=wz - P['play.height_tolerance'])
    arm = MoveItArm(node, limits)
    executor, _ = spin_in_background(node)
    max_rot = math.radians(P['play.max_rotation_deg'])
    ok = True

    def go(y):
        if not y_lo <= y <= y_hi:
            print(f'  refused: y {y:.3f} outside {y_lo:.3f}..{y_hi:.3f}')
            return False
        good, msg = arm.move_straight(x0, y, wz, quat, tool_length=0.0, max_rotation=max_rot)
        (log.info if good else log.error)(f'y -> {y:.3f}: {msg}')
        return good

    def sweep(y1, y2):
        for y in (y1, y2):
            if not y_lo <= y <= y_hi:
                print(f'  refused: y {y:.3f} outside {y_lo:.3f}..{y_hi:.3f}')
                return False
        if not 0.005 <= cli.speed <= 0.3:
            print('  --speed must be between 0.005 and 0.3 m/s')
            return False
        if not go(y1):
            return False
        # Plan both legs ONCE (the second starts where the first ends), check both for
        # height and rotation, then just alternate them: same timing every pass.
        legs = []
        start = None
        for a, b in ((y1, y2), (y2, y1)):
            traj, msg = arm.plan_tool_to(x0, b, wz, quat, 0.0, start=start)
            if traj is None:
                log.error(f'leg {a:.3f} -> {b:.3f}: {msg}')
                return False
            arm.slow_down(traj, abs(b - a) / cli.speed)
            good, why = arm.check_trajectory(traj, 0.0, quat=quat, max_rotation=max_rot)
            if not good:
                log.error(f'leg {a:.3f} -> {b:.3f} rejected: {why}')
                return False
            legs.append(traj)
            start = (traj.joint_names, traj.points[-1].positions)
        last = legs[0].points[-1].time_from_start
        log.info(f'sweeping y {y1:.3f} <-> {y2:.3f}: {last.sec + last.nanosec * 1e-9:.1f} s per '
                 f'leg at 100% pendant speed. Ctrl+C to stop.')
        n = 0
        while cli.cycles <= 0 or n < cli.cycles:
            for traj in legs:
                if not arm.execute(traj):
                    log.error('execution failed; stopping the sweep')
                    return False
            n += 1
            log.info(f'round trip {n} done')
        return True

    try:
        if not arm.wait_until_ready():
            raise RuntimeError('arm not ready')
        arm.activate_trajectory_controller()
        cur = arm.current_wrist_pose()
        print(f'Holding x = {x0:.3f}, wrist z = {wz:.4f}, orientation from the place. '
              f'Now at y = {cur.position.y:.3f}. Allowed y: {y_lo:.3f}..{y_hi:.3f}')
        if abs(cur.position.x - x0) > 0.003 or abs(cur.position.z - wz) > 0.003:
            raise RuntimeError(f'the wrist is not at the place point/height (now x '
                               f'{cur.position.x:.3f}, z {cur.position.z:.3f}). Run '
                               '`pick_striker --place` first.')
        if cli.sweep is not None:
            log.info(f'command: sweep between y {cli.sweep[0]:.3f} and {cli.sweep[1]:.3f} at '
                     f'{cli.speed:.3f} m/s' + (f', {cli.cycles} round trips' if cli.cycles else ''))
            ok = sweep(*cli.sweep)
        elif cli.y is not None:
            ok = go(cli.y)
        else:
            y = cur.position.y
            while True:
                cmd = input('slide_y> ').strip().lower()
                if cmd in ('q', 'quit', 'exit'):
                    break
                try:
                    if cmd == 'h':
                        target = y0
                    elif cmd[:1] in '+-' and len(cmd) > 1:
                        target = y + float(cmd) / 100.0       # cm steps
                    else:
                        target = float(cmd)
                except ValueError:
                    print('  0.62 = go to y 0.62 | +2 / -2 = step cm | h = place point | q')
                    continue
                if go(target):
                    y = target
    except RuntimeError as e:
        log.error(str(e))
        ok = False
    except (KeyboardInterrupt, EOFError):
        arm.cancel()
    finally:
        node.destroy_node()
        MoveItArm.shutdown(executor)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
