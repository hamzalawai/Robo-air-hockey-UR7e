"""CLI: find the striker with the wrist RealSense, pick it up, and (--place) put it on the table.

    CFG=install/ur7e/share/ur7e/config/ur7e.yaml
    ros2 run ur7e pick_striker --dry-run --ros-args --params-file $CFG   # plan only, nothing moves
    ros2 run ur7e pick_striker           --ros-args --params-file $CFG   # asks before every step
    ros2 run ur7e pick_striker --yes --return --ros-args --params-file $CFG

Needs (see launch/pick.launch.py): ur_robot_driver, MoveIt, the RealSense, the
wrist->camera static TF, and striker_detector_node publishing /striker/detection.

It first moves to the saved home pose (``home_joint_positions``, same move as
``home_arm``), so the wrist camera must see the striker AND the red semicircle from
there. ``--no-home`` skips that and starts from wherever the arm is.

Steps (heights are explained in pick_math.py):
  0. open the gripper, average ``pick.samples`` detections (must agree within
     ``pick.max_spread``), and work out the grasp
  1. LOOK: move so the wrist CAMERA is straight above the cube (at its current
     height, kept within ``look_height_min``..``look_height_max``) and detect again from there - the most accurate view we can get.
     Repeats (up to ``look_iters``) until two looks agree within ``look_tol``.
     The open fingers clear the 4 cm cube by only ~4.5 mm per side, so this matters.
  1b. move above the cube: fingertips ``pre_grasp_clearance`` above the blue top,
     fingers turned to line up with the square's sides
  1c. (--center-check only) CENTER CHECKS: at the safe pre-grasp height, then at the HOVER
     (fingertips ``hover_clearance`` above the top). Each pauses so you can check
     from two sides that the cube is centered between the fingers, and jog
     sideways 1-10 mm at a time if not (it never moves down while jogging). The total correction is printed so you can save it as
     ``pick.center_offset_x/y`` (gripper frame) and every later run starts from it.
  2. (--tune-z: you lower it yourself in mm steps and it prints the palm_clearance)
     straight down, slowly, until the gripper palm is ``palm_clearance`` above the
     cube top (fingertips ``finger_length - palm_clearance`` below it). The palm
     never touches the cube, so nothing pushes down on the striker.
  3. close to ``gripper.grip_pos`` (tuned with gripper_tuner, gentle on the foam)
  4. straight up, slowly, to ``lift_height`` above where the top was
  5. (--return) go back to the start pose
Every planned path is FK-checked: the fingertips may never go below
``table_z + pick.min_tip_above_table``. Steps 2 and 4 must be straight lines
(no joint-space fallback) so the fingers can't swing around near the table.
"""

import argparse
import math
import os
import subprocess
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener
from rclpy.utilities import remove_ros_args

from airhockey_msgs.msg import CreaseDetection, StrikerDetection
from ur7e import constants as C
from ur7e import grip_store, play_box
from ur7e.gripper import OBJ_MEANING, RobotiqGripper
from ur7e.home_arm import homing, saved_pose
from ur7e.moveit_interface import MoveItArm, spin_in_background
from ur7e.pick_math import (average_detections, choose_grasp_yaw, pick_heights, quat_rotate,
                            side_margin, tool_down_quat, tool_offset_to_base,
                            wrist_xy_with_camera_over)
from ur7e.safety import WorkspaceLimits, nearest_in_convex

PICK_PARAMS = {
    'pick.fingertip_length': 0.14,     # m, tool flange (= wrist_3_link) -> fingertips. MEASURE
    'pick.finger_length': 0.04,        # m, palm (gripper body between fingers) -> fingertips
    'pick.palm_clearance': 0.005,      # m, palm stays this far ABOVE the cube top when closing
    'pick.pre_grasp_clearance': 0.06,  # m, fingertips above the blue top before descending
    'pick.min_tip_above_table': 0.025, # m, fingertips never lower than this above the table
    'pick.lift_height': 0.10,          # m, fingertips above the old top after lifting
    'pick.slow_speed': 0.02,           # m/s, cap for the descent onto the cube
    'pick.lift_speed': 0.06,           # m/s, cap for lifting the gripped striker
    'place.speed_factor': 2.5,         # moves to the semicircle: this x MoveIt's timing,
    'place.max_joint_speed': 1.57,     #   but no joint faster than this (rad/s, ~half the limit)
    'pick.gripper_yaw_offset': 0.0,    # rad, if the fingers end up diagonal to the square use 0.785
    'pick.look_height_min': 0.22,      # m, close look: camera above the blue top. Keeps the
    'pick.look_height_max': 0.35,      #   camera's current height if it's in this range (only
                                       #   moves sideways), else the nearest limit
    'pick.look_iters': 2,              # close looks at most
    'pick.look_tol': 0.01,             # m, stop looking when a new look moves the target less
    'pick.hover_clearance': 0.01,      # m, fingertips above the top for the centering check
    'pick.center_offset_x': 0.0,       # m, saved centering correction, wrist_3 frame x
    'pick.center_offset_y': 0.0,       # m, saved centering correction, wrist_3 frame y
    'pick.open_gap': 0.049,            # m, distance between the open fingers
    'pick.cube_width': 0.04,           # m
    'pick.samples': 10,                # detections to average
    'pick.max_spread': 0.005,          # m, they must agree within this
    'pick.detection_timeout': 10.0,    # s
    'place.table_height': 0.066,       # m, air hockey surface above the lower table (measured)
    'place.approach_height': 0.10,     # m, striker BOTTOM above the lower table while moving
                                       #   over the air hockey table (its edge is at 6.6 cm)
    'place.bottom_height': 0.069,      # m, striker bottom above the lower table when placed.
                                       #   Tune with --tune-place
    'place.min_bottom_height': 0.069,  # m, hard floor for the striker bottom once lifted
    'gripper.grip_pos': 74,
    'gripper.open_pos': 0,
    'gripper.speed': 30,
    'gripper.force': 0,
}


class Aborted(Exception):
    pass


def place_center(crease, box, registration):
    """Place close to the crease with room for the measured XY placement error."""
    if not all(map(math.isfinite, crease)):
        raise Aborted('Invalid crease coordinates')
    margin = 0.005  # Stand 5 mm inside the gameplay limits after lowering.
    inner = play_box.PlayBox(box.x_min + margin, box.x_max - margin,
                             box.y_min + margin, box.y_max - margin,
                             max(0., box.goal_corner_cut - (2 - math.sqrt(2)) * margin))
    polygon = play_box.box_in_base(inner, *registration)
    point = nearest_in_convex(polygon, *crease)
    shift = math.dist(crease, point)
    if not math.isfinite(shift) or shift > 2 * margin:
        raise Aborted(f'Crease needs a {shift * 1000:.1f} mm placement correction. '
                      'Check the detected crease and the table registration before placement.')
    return point


def register_table(log, layout, output):
    """Re-measure base_link -> table from the two tags (wrist RealSense, arm still at home)
    and write ``output``. The striker detector and play_box_markers reload it."""
    if not os.path.isfile(layout):
        raise Aborted(f'marker layout {layout} not found (run from the repository root, '
                      'or pass -p marker_layout:=...; --no-register to skip)')
    time.sleep(1.0)                          # let the arm settle before sampling
    log.info('Measuring the table from the tags ...')
    run = subprocess.run(['ros2', 'run', 'vision', 'table_to_base_aruco', '--layout', layout,
                          '--output', output], capture_output=True, text=True, timeout=90)
    for line in (run.stdout + run.stderr).splitlines():
        if line.strip() and 'frames with both tags' not in line:
            log.info(f'  {line.strip()}')
    if run.returncode != 0:
        raise Aborted('table registration from the tags failed (see above; --no-register '
                      'to keep the previous one)')
    time.sleep(1.5)                          # the detector reloads the file on its next cloud


def main(args=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dry-run', action='store_true',
                    help='detect + plan + IK-check, but move nothing (gripper untouched)')
    ap.add_argument('--yes', action='store_true', help="don't ask before each step")
    ap.add_argument('--center-check', action='store_true',
                    help='pause above the cube to check/jog the x-y centering (off by default; '
                         'the saved pick.center_offset_x/y is always applied)')
    ap.add_argument('--tune-z', action='store_true',
                    help='stop at the hover and lower the gripper in small steps yourself; '
                         'prints the pick.palm_clearance to save')
    ap.add_argument('--lift-cm', type=float, default=None,
                    help='after gripping, raise the striker so its BOTTOM is this many cm above '
                         'the surface it stood on (it is lifted exactly this much from the grip). '
                         'Default: pick.lift_height above the cube top')
    ap.add_argument('--place', action='store_true',
                    help='after picking, put the striker on the front point of the red '
                         'semicircle at the robot end of the table, and KEEP HOLDING it. '
                         'Stops at place.approach_height so you lower it yourself until it just '
                         'touches (the height changes run to run); see --no-tune')
    ap.add_argument('--tune-place', action='store_true',
                    help='same as --place (kept for old scripts)')
    ap.add_argument('--no-tune', action='store_true',
                    help='with --place: go straight down to the fixed place.bottom_height '
                         'instead of lowering it yourself')
    ap.add_argument('--return', dest='go_back', action='store_true',
                    help='go back to the start pose after lifting')
    ap.add_argument('--no-register', action='store_true',
                    help="don't re-measure the table from the tags at the home pose")
    ap.add_argument('--no-home', action='store_true',
                    help="don't move to home_joint_positions first; start from the current pose")
    cli = ap.parse_args(remove_ros_args(args if args is not None else sys.argv)[1:])
    if cli.lift_cm is not None and not 0.5 <= cli.lift_cm <= 30.0:
        ap.error('--lift-cm must be between 0.5 and 30')
    cli.place = cli.place or cli.tune_place
    cli.tune_place = cli.place and not cli.no_tune     # placing = tuning, unless --no-tune
    if cli.no_tune and not cli.place:
        ap.error('--no-tune only makes sense with --place')
    if cli.tune_place and not sys.stdin.isatty():
        print('pick_striker: no terminal to type in (launched?), so placing at the fixed '
              'place.bottom_height as with --no-tune', file=sys.stderr)
        cli.tune_place = False
    if cli.place and (cli.go_back or cli.lift_cm is not None):
        ap.error('--place/--tune-place cannot be combined with --return or --lift-cm')

    rclpy.init(args=args)
    node = Node('pick_striker')
    play_height_file = node.declare_parameter('play_height_file', grip_store.DEFAULT_PATH).value
    # Table registration, re-measured from the two tags at the home pose on every run
    # (paths relative to where you launch, normally the repository root).
    registration_file = node.declare_parameter('table_registration', 'table_to_base_live.yaml').value
    marker_layout = node.declare_parameter(
        'marker_layout', 'src/vision/calibration/marker_layout.yaml').value
    for name, default in PICK_PARAMS.items():
        node.declare_parameter(name, default)
    P = {name: node.get_parameter(name).value for name in PICK_PARAMS}
    box = play_box.from_params(lambda name: node.declare_parameter(name, 0.0).value) if cli.place else None
    arm = MoveItArm(node)
    log = node.get_logger()

    samples, lock = [], threading.Lock()
    collecting = threading.Event()

    def on_det(msg: StrikerDetection):
        if collecting.is_set():
            with lock:
                samples.append((msg.x, msg.y, msg.top_z, msg.yaw, msg.table_z))
    node.create_subscription(StrikerDetection, '/striker/detection', on_det, 10)

    crease_samples = []
    crease_collecting = threading.Event()

    def on_crease(msg: CreaseDetection):
        if crease_collecting.is_set():
            with lock:
                crease_samples.append((msg.front_x, msg.front_y, msg.surface_z, msg.radius,
                                       msg.center_x, msg.center_y))
    node.create_subscription(CreaseDetection, '/crease/detection', on_crease, 10)
    executor, _ = spin_in_background(node)

    def confirm(what: str):
        if cli.yes or cli.dry_run:
            return
        ans = input(f'\n>>> NEXT: {what}\n    Enter = go, q = abort: ').strip().lower()
        if ans.startswith('q'):
            raise Aborted('aborted by user')

    gripper = None
    ok = False
    try:
        if not arm.wait_until_ready():
            raise Aborted('arm not ready')
        if not cli.dry_run:
            if not (arm.trajectory_controller_active() or
                    (arm.activate_trajectory_controller() and arm.trajectory_controller_active())):
                raise Aborted('could not confirm the scaled trajectory controller is active')

        # ---------------------------------------------------------- home first
        if not cli.no_home:
            try:
                home = saved_pose(node, 'home')
            except ValueError as ex:
                raise Aborted(str(ex))
            if cli.dry_run:
                log.info(f'dry run: would move to the home pose {home} first; '
                         'detecting from the CURRENT pose instead')
            else:
                confirm(f'move to the home pose {home}')
                with homing(arm, node):              # same check as home_arm
                    ok_home, msg = arm.move_to_joints(C.UR_JOINT_NAMES, home)
                if not ok_home:
                    raise Aborted(f'move to the home pose failed: {msg} '
                                  '(use --no-home to start from the current pose)')
                log.info('At the home pose')
                if not cli.no_register:
                    register_table(log, marker_layout, registration_file)
        start = arm.joint_state()
        start_names, start_pos = list(start.name), list(start.position)

        # ---------------------------------------------------------- gripper open
        if not cli.dry_run:
            ip = os.environ.get('EE106_UR_ROBOT_IP')
            if not ip:
                raise Aborted('EE106_UR_ROBOT_IP is not set (needed for the gripper)')
            gripper = RobotiqGripper(ip)
            if not gripper.is_active():
                input('Gripper is not activated; activation sweeps the fingers fully. '
                      'Make sure nothing is between them, then press Enter...')
                gripper.activate()
            pos, _ = gripper.move(P['gripper.open_pos'], speed=P['gripper.speed'],
                                  force=P['gripper.force'])
            log.info(f'Gripper open (POS {pos})')

        # ---------------------------------------------------------- detect
        def detect(where):
            n = int(P['pick.samples'])
            log.info(f'{where}: collecting {n} detections of the striker (arm still) ...')
            time.sleep(0.5)                       # let the arm settle / old clouds drain
            with lock:
                samples.clear()
            collecting.set()
            t0 = time.monotonic()
            while len(samples) < n and time.monotonic() - t0 < P['pick.detection_timeout']:
                time.sleep(0.05)
            collecting.clear()
            with lock:
                got = list(samples)
            if len(got) < n:
                raise Aborted(f'{where}: only {len(got)}/{n} detections in '
                              f'{P["pick.detection_timeout"]:.0f} s. Can the camera see the cube? '
                              'Check the striker_detector log / /striker/markers in RViz.')
            vals, spread = average_detections(got)
            if spread > P['pick.max_spread']:
                raise Aborted(f'{where}: detections jump around by {spread * 1000:.1f} mm '
                              f'(> {P["pick.max_spread"] * 1000:.0f} mm). Not grabbing.')
            x, y, top, yaw, table = vals
            log.info(f'{where}: square at ({x:.4f}, {y:.4f}), top {top:.4f} '
                     f'({(top - table) * 100:.1f} cm up), yaw {math.degrees(yaw):.1f} deg, '
                     f'spread {spread * 1000:.1f} mm')
            return vals

        def detect_crease(where):
            n = int(P['pick.samples'])
            log.info(f'{where}: collecting {n} detections of the red semicircle ...')
            time.sleep(0.5)
            with lock:
                crease_samples.clear()
            crease_collecting.set()
            deadline = time.monotonic() + P['pick.detection_timeout']
            checked = count = 0
            spread = math.inf
            try:
                while time.monotonic() < deadline:
                    with lock:
                        count = len(crease_samples)
                        batch = crease_samples[-n:] if count >= n and count != checked else None
                    if batch is not None:
                        checked = count
                        got = np.array(batch)
                        fx, fy, sz, r, cx, cy = map(float, np.median(got, axis=0))
                        spread = float(np.max(np.hypot(got[:, 0] - fx, got[:, 1] - fy)))
                        if math.isfinite(sz) and math.isfinite(r) and spread <= 2 * P['pick.max_spread']:
                            break
                    time.sleep(0.05)
                else:
                    detail = (f'last spread {spread * 1000:.1f} mm' if checked else f'{count}/{n} detections')
                    raise Aborted(f'{where}: no stable red semicircle within the detection timeout ({detail}). '
                                  'Check the whole robot-end arc in the wrist camera and /crease/markers in RViz.')
            finally:
                crease_collecting.clear()
            if not np.max(np.hypot(got[:, 4]-cx, got[:, 5]-cy)) <= 2 * P['pick.max_spread']:
                cx = cy = math.nan
            log.info(f'{where}: crease front point ({fx:.4f}, {fy:.4f}), radius {r * 100:.1f} cm, '
                     f'surface z {sz:.4f}, spread {spread * 1000:.1f} mm')
            return fx, fy, sz, cx, cy

        # camera position on the wrist (from TF: launch/pick.launch.py)
        tf_buffer = Buffer()
        TransformListener(tf_buffer, node)
        try:
            tf = tf_buffer.lookup_transform(C.IK_LINK, C.WRIST_CAMERA_FRAME, Time(),
                                            timeout=Duration(seconds=3.0))
        except TransformException as ex:
            raise Aborted(f'no TF {C.IK_LINK} -> {C.WRIST_CAMERA_FRAME}: {ex}')
        tr = tf.transform.translation
        cam_in_wrist = (tr.x, tr.y, tr.z)

        cur = arm.current_wrist_pose()
        if cur is None:
            raise Aborted('could not get the current wrist pose (FK)')
        cur_q = (cur.orientation.x, cur.orientation.y, cur.orientation.z, cur.orientation.w)
        down = C.PADDLE_DOWN_QUAT_XYZW
        L = float(P['pick.fingertip_length'])
        slow = float(P['pick.slow_speed'])
        T = {}   # current target: x, y, top, table, yaw, q, h

        def set_target(vals, ref_q):
            x, y, top, yaw, table = vals
            grasp_yaw = choose_grasp_yaw(yaw, P['pick.gripper_yaw_offset'], ref_q, down)
            q = tool_down_quat(grasp_yaw, down)
            grasp_depth = P['pick.finger_length'] - P['pick.palm_clearance']
            h = pick_heights(top, table, P['pick.pre_grasp_clearance'], grasp_depth,
                             P['pick.lift_height'], P['pick.min_tip_above_table'])
            T.update(x=x, y=y, top=top, table=table, yaw=yaw, grasp_yaw=grasp_yaw, q=q, h=h)
            # fingertips (tool tip) may never go below the floor anywhere on any path
            arm.limits = WorkspaceLimits(-5.0, 5.0, -5.0, 5.0, z_min=h.floor_tip_z - 1e-4)

        def grasp_xy():
            """Square center + the saved/jogged centering correction (gripper frame)."""
            ox, oy = tool_offset_to_base(T['q'], P['pick.center_offset_x'],
                                         P['pick.center_offset_y'])
            return T['x'] + ox, T['y'] + oy

        def move_wrist(label, wx, wy, tip_z, cartesian_only, slow_dist=None, ask=True,
                       speed=None, fast=False):
            traj, msg = arm.plan_tool_to(wx, wy, tip_z, T['q'], L, cartesian=True,
                                         joint_fallback=not cartesian_only)
            if traj is None:
                raise Aborted(f'{label}: {msg}')
            if slow_dist is not None:
                arm.slow_down(traj, slow_dist / (speed or slow))
            if fast:
                arm.speed_up(traj, float(P['place.speed_factor']),
                             float(P['place.max_joint_speed']))
            last = traj.points[-1].time_from_start
            dur = last.sec + last.nanosec * 1e-9
            if cli.dry_run:
                good, why = arm.check_trajectory(traj, L)
                print(f'  [dry-run] {label}: planned, {dur:.1f} s, safety check: {why}')
                return
            if ask:
                confirm(f'{label} (fingertips to z={tip_z:.3f}, {dur:.1f} s)')
            good, why = arm.run_trajectory(traj, L)
            if not good:
                raise Aborted(f'{label}: {why}')
            log.info(f'{label}: done')

        def ik_check(label, tip_z):
            gx, gy = grasp_xy()
            sol = arm.compute_ik(arm.wrist_pose(gx, gy, tip_z, T['q'], L))
            print(f'  [dry-run] {label}: IK {"OK" if sol is not None else "FAILED"} at '
                  f'fingertip z={tip_z:.3f}')
            return sol is not None

        def place(grasp_tip_z, crease_far, start_bottom):
            """Striker is held with its bottom at approach_height. Put it on the crease."""
            # Bottom height above the lower table = start_bottom + (tip_z - grasp_tip_z):
            # when gripped, its bottom was on the lower table (0) or on the air hockey table
            # (table_height). From now on every path keeps the bottom >= min_bottom.
            def tip_for(bottom):
                return grasp_tip_z + bottom - start_bottom
            arm.limits = WorkspaceLimits(-5.0, 5.0, -5.0, 5.0,
                                         z_min=tip_for(P['place.min_bottom_height']) - 1e-4)
            approach_tip = tip_for(P['place.approach_height'])

            # close look: camera straight above the far estimate of the front point
            cur_p = arm.current_wrist_pose()
            cam_now = cur_p.position.z + quat_rotate(T['q'], cam_in_wrist)[2]
            look = min(max(cam_now - crease_far[2], P['pick.look_height_min']),
                       P['pick.look_height_max'])
            cam_dz = quat_rotate(T['q'], cam_in_wrist)[2]
            look_tip = max(crease_far[2] + look - cam_dz - L, approach_tip)
            wx, wy = wrist_xy_with_camera_over(crease_far[:2], T['q'], cam_in_wrist)
            move_wrist('place 1/3: camera straight above the red semicircle', wx, wy, look_tip,
                       cartesian_only=True, fast=True)
            fx, fy, sz, cx, cy = detect_crease('close look at the semicircle')
            center = None
            if box is not None:
                crease = (fx, fy)
                registration = play_box.load_registration(registration_file)
                fx, fy = place_center(crease, box, registration)
                if all(map(math.isfinite, (cx, cy, sz))):
                    center = play_box.base_to_table((cx, cy, sz), *registration)
                log.info(f'Placement adjusted {1000 * math.dist(crease, (fx, fy)):.1f} mm '
                         'from the detected crease for play-box clearance.')
            ox, oy = tool_offset_to_base(T['q'], P['pick.center_offset_x'],
                                         P['pick.center_offset_y'])
            px, py = fx + ox, fy + oy
            log.info(f'place point ({px:.4f}, {py:.4f})')
            move_wrist(f'place 2/3: over the front point, bottom '
                       f'{P["place.approach_height"] * 100:.1f} cm up', px, py, approach_tip,
                       cartesian_only=True, fast=True)

            if cli.tune_place:
                bottom = P['place.approach_height']
                while True:
                    ans = input(
                        f'\n>>> PLACE HEIGHT: striker bottom {bottom * 100:.1f} cm above the lower '
                        f'table (air hockey surface ~{P["place.table_height"] * 100:.1f} cm).\n'
                        '    "d 2" = down 2 mm, "u 5" = up 5 mm (1-10 mm). Stop when it JUST '
                        'touches.\n    Enter = keep it here (and keep holding);  q = abort: '
                    ).strip().lower()
                    if ans.startswith('q'):
                        raise Aborted('aborted during place tuning')
                    if not ans:
                        break
                    parts = ans.split()
                    try:
                        cmd, mm = parts[0], float(parts[1])
                        assert cmd in ('d', 'u') and 0 < mm <= 10
                    except (IndexError, ValueError, AssertionError):
                        print('    format: d 2   or   u 5   (1-10 mm)')
                        continue
                    new = bottom + (mm if cmd == 'u' else -mm) / 1000.0
                    if new < P['place.min_bottom_height']:
                        print(f'    refused: below place.min_bottom_height '
                              f'({P["place.min_bottom_height"] * 100:.1f} cm)')
                        continue
                    move_wrist(f'z {cmd} {mm:g} mm', px, py, tip_for(new), cartesian_only=True,
                               slow_dist=mm / 1000.0, ask=False)
                    bottom = new
                if abs(bottom - P['place.bottom_height']) > 5e-4:
                    print(f'    NOTE: differs from place.bottom_height '
                          f'({P["place.bottom_height"] * 100:.1f} cm)')
                print(f'\n    Striker bottom at {bottom * 100:.1f} cm above the lower table. '
                      'This run\'s play height is saved from here.'
                      f'\n    (--no-tune uses place.bottom_height in config/ur7e.yaml instead; '
                      f'this run would be bottom_height: {bottom:.4f})')
                return bottom, center
            b = P['place.bottom_height']
            move_wrist(f'place 3/3: slowly down, bottom to {b * 100:.1f} cm', px, py,
                       tip_for(b), cartesian_only=True,
                       slow_dist=P['place.approach_height'] - b)
            return b, center

        # ---------------------------------------------------------- 0. first (far) look
        set_target(detect('start pose'), cur_q)
        if cli.place:
            # find the place spot BEFORE picking: after the pick the camera can't see it
            crease_far = detect_crease('start pose')
            # Which surface is the striker standing on? Its detected support surface vs the
            # red line (on the air hockey table): ~0 apart = air hockey table, ~6.6 cm = lower.
            # Only used to pick between the two; the camera's ~1 cm error doesn't matter.
            gap = crease_far[2] - T['table']
            on_air_hockey = gap < P['place.table_height'] / 2
            start_bottom = P['place.table_height'] if on_air_hockey else 0.0
            log.info(f'striker is standing on the {"AIR HOCKEY" if on_air_hockey else "LOWER"} '
                     f'table (its surface is {gap * 100:.1f} cm below the red line)')

        # ---------------------------------------------------------- 1. close look(s)
        # Keep the camera at its current height if that's usable: no pointless climb.
        cam_now = cur.position.z + quat_rotate(cur_q, cam_in_wrist)[2]
        look_h = min(max(cam_now - T['top'], P['pick.look_height_min']), P['pick.look_height_max'])
        log.info(f'close look with the camera {look_h * 100:.0f} cm above the cube top '
                 f'(now {(cam_now - T["top"]) * 100:.0f} cm)')
        for i in range(int(P['pick.look_iters'])):
            wx, wy = wrist_xy_with_camera_over((T['x'], T['y']), T['q'], cam_in_wrist)
            cam_z = T['top'] + look_h
            cam_dz = quat_rotate(T['q'], cam_in_wrist)[2]     # camera height above the wrist
            move_wrist(f'1/3 look: camera straight above the cube (look {i + 1})', wx, wy,
                       cam_z - cam_dz - L, cartesian_only=False)
            if cli.dry_run:
                break
            old = (T['x'], T['y'])
            set_target(detect(f'close look {i + 1}'), T['q'])
            moved = math.hypot(T['x'] - old[0], T['y'] - old[1])
            log.info(f'close look {i + 1} moved the target by {moved * 1000:.1f} mm')
            if moved < P['pick.look_tol']:
                break
        else:
            if not cli.dry_run and int(P['pick.look_iters']) > 1:
                log.warn('close looks still disagree; check the hover carefully')

        h = T['h']
        top, table = T['top'], T['table']
        margin = side_margin(P['pick.open_gap'], P['pick.cube_width'])
        print(f'\nStriker square at x={T["x"]:.4f} y={T["y"]:.4f} (base_link), '
              f'yaw {math.degrees(T["yaw"]):.1f} deg')
        print(f'  lower table z {table:.3f}   blue top z {top:.3f}  '
              f'({(top - table) * 100:.1f} cm above it)')
        print(f'  fingertips:  pre-grasp {h.pre_tip_z:.3f}   grasp {h.grasp_tip_z:.3f}   '
              f'lift {h.lift_tip_z:.3f}   floor {h.floor_tip_z:.3f}')
        palm_gap = h.grasp_tip_z + P['pick.finger_length'] - top
        print(f'  at the grasp: palm {palm_gap * 1000:.0f} mm above the cube top, fingertips '
              f'{(top - h.grasp_tip_z) * 100:.1f} cm down the cube')
        print(f'  open fingers clear the cube by ~{margin * 1000:.1f} mm per side when centered; '
              f'centering offset ({P["pick.center_offset_x"] * 1000:.1f}, '
              f'{P["pick.center_offset_y"] * 1000:.1f}) mm (gripper frame)')
        for w in h.warnings:
            print(f'  WARNING: {w}')

        # ---------------------------------------------------------- 2-4. down to the grip
        gx, gy = grasp_xy()
        smooth = not (cli.center_check or cli.tune_z or cli.dry_run)
        if smooth:
            # ONE trajectory: across to above the cube, then straight down (slowly) to the
            # grip height. No stop to replan in between. Still FK-checked as a whole, and
            # still goes OVER the cube first, never diagonally into it.
            t1, msg = arm.plan_tool_to(gx, gy, h.pre_tip_z, T['q'], L, cartesian=True)
            if t1 is None:
                raise Aborted(f'move above the striker: {msg}')
            t2, msg = arm.plan_tool_to(gx, gy, h.grasp_tip_z, T['q'], L,
                                       start=(t1.joint_names, t1.points[-1].positions))
            if t2 is None:
                raise Aborted(f'straight down around the cube: {msg}')
            arm.slow_down(t2, (h.pre_tip_z - h.grasp_tip_z) / slow)
            traj = arm.concat(t1, t2)
            last = traj.points[-1].time_from_start
            confirm(f'2/3 over the striker and straight down around it '
                    f'({last.sec + last.nanosec * 1e-9:.1f} s)')
            good, why = arm.run_trajectory(traj, L)
            if not good:
                raise Aborted(f'down to the grip: {why}')
            log.info('2/3 at the grip height')
            grasp_tip_z = h.grasp_tip_z
        else:
            # ---------------------------------------------------------- 2. above the cube
            gx, gy = grasp_xy()
            move_wrist('2/5 move above the striker', gx, gy, h.pre_tip_z, cartesian_only=False)
            if cli.dry_run:
                ok = ik_check('grasp pose', h.grasp_tip_z) & ik_check('lift pose', h.lift_tip_z)
                raise Aborted('Dry run finished; nothing moved.' if ok else 'Dry run found a problem.')

            # ---------------------------------------------------------- 3. center checks
            jog = [0.0, 0.0]                      # this run's correction, gripper frame
            G = {'x': gx, 'y': gy}

            def center_check(tip_z, where):
                """Pause, let the user jog sideways at this height. Never moves down."""
                while not cli.yes:
                    ans = input(
                        f'\n>>> CENTER CHECK ({where}). Look from TWO sides.\n'
                        '    Fingers PARALLEL to the cube faces? (if diagonal: q, set gripper_yaw_offset 0.785)\n'
                        '    Cube centered between the fingers? Jog sideways in mm, GRIPPER frame:\n'
                        '    "x+ 5", "y- 2", ... (1-10 mm; only sideways, never down)\n'
                        '    Enter = centered, continue;  q = abort: ').strip().lower()
                    if ans.startswith('q'):
                        raise Aborted('aborted at the center check')
                    if not ans:
                        return
                    parts = ans.replace('+', ' + ').replace('-', ' - ').split()
                    try:
                        axis, sign, mm = parts[0], parts[1], float(parts[2])
                        assert axis in ('x', 'y') and sign in '+-' and 0 < mm <= 10
                    except (IndexError, ValueError, AssertionError):
                        print('    format: x+ 1   or   y- 2   (1-10 mm)')
                        continue
                    d = (mm if sign == '+' else -mm) / 1000.0
                    jog[0 if axis == 'x' else 1] += d
                    ox, oy = tool_offset_to_base(T['q'], jog[0], jog[1])
                    move_wrist(f'jog {axis}{sign}{mm:g} mm', gx + ox, gy + oy, tip_z,
                               cartesian_only=True, slow_dist=0.01, ask=False)
                    G['x'], G['y'] = gx + ox, gy + oy

            # first check at the SAFE pre-grasp height, before going anywhere near the cube
            if cli.center_check:
                center_check(h.pre_tip_z, f'fingertips {P["pick.pre_grasp_clearance"] * 100:.0f} cm '
                                          'above the cube top')
            hover_z = top + P['pick.hover_clearance']
            move_wrist('3/5 lower to hover just above the cube', G['x'], G['y'], hover_z,
                       cartesian_only=True, slow_dist=h.pre_tip_z - hover_z)
            if cli.center_check:
                center_check(hover_z, f'fingertips ~{P["pick.hover_clearance"] * 100:.0f} cm above the top')
            gx, gy = G['x'], G['y']
            if jog[0] or jog[1]:
                print(f'\n    Centering correction this run: ({jog[0] * 1000:+.1f}, {jog[1] * 1000:+.1f}) mm.'
                      f'\n    To start from it next time, set in config/ur7e.yaml under pick:'
                      f'\n      center_offset_x: {P["pick.center_offset_x"] + jog[0]:.4f}'
                      f'\n      center_offset_y: {P["pick.center_offset_y"] + jog[1]:.4f}')

            # ---------------------------------------------------------- 4. down + grip
            if cli.tune_z:
                # Lower in small steps by hand. tip_z = where the fingertips are, assuming
                # pick.fingertip_length is right; the saved result (palm_clearance) is relative
                # to the measured cube top, so an error in fingertip_length cancels out.
                tip_z = hover_z
                fl = P['pick.finger_length']
                while True:
                    palm = tip_z + fl - top
                    ans = input(
                        f'\n>>> Z TUNING: fingertips {(top - tip_z) * 100:+.1f} cm down the cube '
                        f'(palm {palm * 1000:+.0f} mm above its top, if fingertip_length is right).\n'
                        f'    Planned grasp: {(top - h.grasp_tip_z) * 100:.1f} cm down. Floor: '
                        f'{(top - h.floor_tip_z) * 100:.1f} cm down.\n'
                        '    "d 2" = down 2 mm, "u 5" = up 5 mm (1-10 mm). Watch the palm and the '
                        'striker disk!\n'
                        '    Enter = grip HERE;  q = abort: ').strip().lower()
                    if ans.startswith('q'):
                        raise Aborted('aborted during z tuning')
                    if not ans:
                        break
                    parts = ans.split()
                    try:
                        cmd, mm = parts[0], float(parts[1])
                        assert cmd in ('d', 'u') and 0 < mm <= 10
                    except (IndexError, ValueError, AssertionError):
                        print('    format: d 2   or   u 5   (1-10 mm)')
                        continue
                    new_z = tip_z + (mm if cmd == 'u' else -mm) / 1000.0
                    if new_z < h.floor_tip_z:
                        print(f'    refused: that is below the fingertip floor '
                              f'(min_tip_above_table = {P["pick.min_tip_above_table"] * 100:.1f} cm)')
                        continue
                    move_wrist(f'z {cmd} {mm:g} mm', gx, gy, new_z, cartesian_only=True,
                               slow_dist=mm / 1000.0, ask=False)
                    tip_z = new_z
                grasp_tip_z = tip_z
                print(f'\n    Gripping with the palm at {(tip_z + fl - top) * 1000:+.1f} mm above the cube top.'
                      f'\n    To grip at this height every time, set in config/ur7e.yaml under pick:'
                      f'\n      palm_clearance: {tip_z + fl - top:.4f}')
            else:
                move_wrist('4/5 slowly lower around the cube', gx, gy, h.grasp_tip_z, cartesian_only=True,
                           slow_dist=hover_z - h.grasp_tip_z)
                grasp_tip_z = h.grasp_tip_z

        confirm(f'close the gripper to {P["gripper.grip_pos"]}')
        pos, obj = gripper.move(P['gripper.grip_pos'], speed=P['gripper.speed'],
                                force=P['gripper.force'])
        log.info(f'Grip request {P["gripper.grip_pos"]}: POS {pos}, OBJ {obj} ({OBJ_MEANING.get(obj, "?")})')
        if obj == 1:
            raise Aborted('Gripper reported opening contact during the close request. Check starting jaw position.')
        if pos < P['gripper.grip_pos'] - 5:
            log.warn(f'Fingers stopped early at {pos} (cube wider than expected or misaligned)')
        time.sleep(0.3)

        if cli.place:
            lift_tip_z = grasp_tip_z + P['place.approach_height'] - start_bottom
            label = (f'3/3 slowly lift the striker: bottom to '
                     f'{P["place.approach_height"] * 100:.1f} cm above the lower table')
        elif cli.lift_cm is not None:
            # The striker stood on the table, so raising the grip by X puts its bottom X up.
            # Exact, and independent of the camera's height estimates.
            lift_tip_z = grasp_tip_z + cli.lift_cm / 100.0
            label = f'3/3 slowly lift the striker: bottom to {cli.lift_cm:.1f} cm above the table'
        else:
            lift_tip_z = h.lift_tip_z
            label = '3/3 slowly lift the striker'
        if obj == 3:
            log.warn('Requested jaw position reached. The gripper did not detect contact with the cube.')
            label += ' (visually verify the foam cube is held before lifting; q to abort)'
        move_wrist(label, gx, gy, lift_tip_z, cartesian_only=True,
                   slow_dist=lift_tip_z - grasp_tip_z, speed=float(P['pick.lift_speed']))

        if cli.place:
            bottom, crease_center = place(grasp_tip_z, crease_far, start_bottom)
            pose = arm.current_wrist_pose()
            if pose is None:
                raise Aborted('placed, but could not read the wrist pose to save the play height')
            path = grip_store.save({
                'play_wrist_z': float(pose.position.z),         # base_link, THE play height
                'striker_bottom_height': float(bottom),         # m above the lower table
                'place_x': float(pose.position.x), 'place_y': float(pose.position.y),
                'wrist_quat_xyzw': [float(pose.orientation.x), float(pose.orientation.y),
                                    float(pose.orientation.z), float(pose.orientation.w)],
                'fingertip_length': L,
                'crease_center_table': crease_center,
            }, path=play_height_file)
            log.info(f'Saved the play height (wrist z {pose.position.z:.4f}, striker bottom '
                     f'{bottom * 100:.1f} cm above the lower table) to {path}')
            ok = True
            log.info('Striker placed on the red semicircle. Still holding it.')
            raise Aborted('done')

        if cli.go_back:
            confirm('return to the start pose')
            good, why = arm.move_to_joints(start_names, start_pos, L)
            if not good:
                raise Aborted(f'return: {why}')
        ok = True
        log.info('Striker picked up.')
    except Aborted as e:
        if str(e) != 'done':
            (log.info if (cli.dry_run and ok) else log.error)(str(e))
    except KeyboardInterrupt:
        arm.cancel()
        log.warn('Interrupted: motion cancelled')
    except OSError as error:
        log.error(str(error))
    finally:
        if gripper is not None:
            gripper.close()
        node.destroy_node()
        MoveItArm.shutdown(executor)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
