"""Locate the table in base_link with the WRIST RealSense and the two table ArUco tags.

    ros2 launch ur7e pick.launch.py                  # RealSense + wrist TF (+ MoveIt)
    ros2 run vision table_to_base_aruco --layout src/vision/calibration/marker_layout.yaml \\
        --output table_to_base_live.yaml \\
        [--camera-pose src/vision/calibration/camera_pose.yaml]

Hold the arm still with the wrist camera seeing BOTH tags (e.g. `ros2 run ur7e home_arm`).
The tags' table-frame corners come from the same marker_layout.yaml the overhead webcam
calibration uses, so:

    base_link -> table             written to --output (what arm.launch.py loads)
    table -> overhead_camera       from camera_pose.yaml (calibrate_extrinsics.py)
    base_link -> overhead_camera   printed (and saved) when --camera-pose is given

That works for any webcam placement and any robot: only the wrist camera's TF
(pick.launch.py) and the measured tag layout are needed.

How: each RealSense colour frame -> ArUco corners; the median corners of N frames;
TF base_link <- camera_color_optical_frame (robot kinematics + wrist mount + the
RealSense's own depth->colour extrinsics). The arm must not move while sampling.

Default (level table): each tag is solved ON ITS OWN (tag size + intrinsics only), giving
its center. The table is flat and both tags sit at the same height, so the camera's small
mounting tilt is corrected by rotating the camera (about the horizontal axis across the
tag line) until both centers are level; the table is then level in base_link, its yaw and
position fitted to the two centers. This re-measures a moved table AND a bumped camera
every time. --free-tilt: the older 8-corner solve that also estimates the table's tilt
(only as good as the wrist camera's mounting angle).
"""

import argparse
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from rclpy.utilities import remove_ros_args
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener
import yaml

from vision.aruco_layout import Layout, make_detector, ordered_corners, solve_pose
from vision.homography import quaternion_rotation
from vision.table_to_base_calibrator import rotation_quaternion

COLOR_TOPIC = '/camera/camera/color/image_raw'
INFO_TOPIC = '/camera/camera/color/camera_info'


def to_matrix(rotation, translation):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rotation, np.ravel(translation)
    return m


def tf_matrix(tf):
    t, q = tf.transform.translation, tf.transform.rotation
    return to_matrix(quaternion_rotation((q.x, q.y, q.z, q.w)), (t.x, t.y, t.z))


def pose_dict(m, parent, child, **extra):
    return {'parent_frame': parent, 'child_frame': child,
            'translation': [float(v) for v in m[:3, 3]],
            'rotation_xyzw': [float(v) for v in rotation_quaternion(m[:3, :3])], **extra}


def table_in_base(base_from_camera, rvec, tvec):
    """base_link <- table, from base <- camera (4x4) and solvePnP's table -> camera."""
    rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float))
    return base_from_camera @ to_matrix(rotation, tvec)


def corner_errors_m(errors_px, object_points, rvec, tvec, matrix):
    """Pixel errors -> meters on the tag plane (pixel error x depth / focal length)."""
    rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float))
    depth = (object_points @ rotation.T + np.ravel(tvec))[:, 2]
    focal = (matrix[0, 0] + matrix[1, 1]) / 2
    return np.asarray(errors_px) * depth / focal


def image_to_gray(msg):
    data = np.frombuffer(msg.data, dtype=np.uint8)
    if msg.encoding in ('rgb8', 'bgr8'):
        img = data.reshape(msg.height, msg.step)[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY if msg.encoding == 'rgb8' else cv2.COLOR_BGR2GRAY)
    if msg.encoding in ('mono8', '8UC1'):
        return data.reshape(msg.height, msg.step)[:, :msg.width].copy()
    raise ValueError(f'unsupported image encoding {msg.encoding!r}')


def collect(node, layout, args):
    """N frames of 8 tag corners + the base <- camera TF at each, with the arm still."""
    buf = Buffer()
    TransformListener(buf, node)
    detect = make_detector(layout.dictionary)
    state = {'info': None, 'frames': [], 'seen': 0, 'last_ids': None}

    def on_info(msg):
        state['info'] = msg

    def on_image(msg):
        if len(state['frames']) >= args.samples or state['info'] is None:
            return
        state['seen'] += 1
        corners, ids, _ = detect(image_to_gray(msg))
        state['last_ids'] = [] if ids is None else sorted(ids.ravel().tolist())
        found = ordered_corners(corners, ids, layout.ids)
        if found is None:
            return
        try:
            tf = buf.lookup_transform(args.base_frame, msg.header.frame_id,
                                      Time.from_msg(msg.header.stamp), Duration(seconds=0.5))
        except TransformException:
            try:   # the arm must be still anyway; fall back to the newest transform
                tf = buf.lookup_transform(args.base_frame, msg.header.frame_id, Time())
            except TransformException as ex:
                node.get_logger().warn(f'no TF {args.base_frame} -> {msg.header.frame_id}: {ex}',
                                       throttle_duration_sec=2.0)
                return
        state['frames'].append((found, tf_matrix(tf), msg.header.frame_id))

    # Best-effort subscriptions match the RealSense publishers whatever QoS they use.
    node.create_subscription(CameraInfo, args.info_topic, on_info, qos_profile_sensor_data)
    node.create_subscription(Image, args.image_topic, on_image, qos_profile_sensor_data)
    deadline = time.monotonic() + args.timeout
    last_report = 0.0
    while len(state['frames']) < args.samples and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        if time.monotonic() - last_report > 3.0:
            last_report = time.monotonic()
            print(f'  {len(state["frames"])}/{args.samples} frames with both tags '
                  f'(tags seen in the last frame: {state["last_ids"]})', flush=True)
    if state['info'] is None:
        raise RuntimeError(f'no camera_info on {args.info_topic}. Is pick.launch.py running?')
    if len(state['frames']) < args.samples:
        raise RuntimeError(
            f'only {len(state["frames"])}/{args.samples} frames showed both tags {layout.ids} '
            f'in {args.timeout:.0f} s ({state["seen"]} frames checked). Move the wrist camera so '
            'it sees both tags, flat and unobstructed.')
    return state['info'], state['frames']


def solve(layout, info, frames, max_motion=0.002):
    corners = np.median(np.array([f[0] for f in frames]), axis=0)
    poses = np.array([f[1] for f in frames])
    motion = float(np.max(np.linalg.norm(poses[:, :3, 3] - poses[0, :3, 3], axis=1)))
    if motion > max_motion:
        raise RuntimeError(f'the wrist camera moved {motion * 1000:.1f} mm while sampling. '
                           'Keep the arm still.')
    matrix = np.array(info.k, dtype=float).reshape(3, 3)
    distortion = np.array(info.d, dtype=float)
    rvec, tvec, errors_px = solve_pose(layout.object_points, corners, matrix, distortion)
    base_table = table_in_base(poses[-1], rvec, tvec)
    errors_m = corner_errors_m(errors_px, layout.object_points, rvec, tvec, matrix)
    return base_table, errors_px, errors_m, float(np.linalg.norm(tvec))


def level_table(layout, info, frames, max_motion=0.002):
    """base_link <- table for a LEVEL table from the two tag centers (each tag solved
    alone). Returns (base_table 4x4, center residuals in m, distance mismatch in m,
    camera level correction in degrees, mean camera->tag distance, the correcting
    rotation in base_link (3x3, about the camera))."""
    corners = np.median(np.array([f[0] for f in frames]), axis=0)
    poses = np.array([f[1] for f in frames])
    motion = float(np.max(np.linalg.norm(poses[:, :3, 3] - poses[0, :3, 3], axis=1)))
    if motion > max_motion:
        raise RuntimeError(f'the wrist camera moved {motion * 1000:.1f} mm while sampling. '
                           'Keep the arm still.')
    matrix = np.array(info.k, dtype=float).reshape(3, 3)
    distortion = np.array(info.d, dtype=float)
    half = layout.side / 2
    square = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
    base_cam = poses[-1]
    centers, ranges = [], []
    for i in range(2):
        ok, rvec, tvec = cv2.solvePnP(square, corners[4 * i:4 * i + 4], matrix, distortion,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok or not np.isfinite(tvec).all():
            raise RuntimeError(f'could not solve tag {layout.ids[i]} on its own')
        ranges.append(float(np.linalg.norm(tvec)))
        centers.append(base_cam[:3, :3] @ np.ravel(tvec) + base_cam[:3, 3])
    # Level the tag-to-tag line: rotate the camera's view about the horizontal axis
    # across it, through the camera, until both tag centers are at the same height.
    eye = base_cam[:3, 3]
    d = centers[1] - centers[0]
    horizontal = math.hypot(d[0], d[1])
    axis = np.cross([d[0] / horizontal, d[1] / horizontal, 0.0], [0.0, 0.0, 1.0])
    angle = math.atan2(d[2], horizontal)
    level = cv2.Rodrigues(-axis * angle)[0]              # tilts the far tag by -angle
    centers = [level @ (c - eye) + eye for c in centers]
    if abs(centers[0][2] - centers[1][2]) > 1e-6:
        raise RuntimeError('internal error levelling the tag centers')
    # Level table: yaw from the tag line, position from both centers.
    layout_centers = [layout.object_points[4 * i:4 * i + 4].mean(axis=0) for i in range(2)]
    lv = layout_centers[1] - layout_centers[0]
    bv = centers[1] - centers[0]
    yaw = math.atan2(bv[1], bv[0]) - math.atan2(lv[1], lv[0])
    rotation = np.array([[math.cos(yaw), -math.sin(yaw), 0.0],
                         [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    translation = np.mean([c - rotation @ lc for c, lc in zip(centers, layout_centers)], axis=0)
    base_table = to_matrix(rotation, translation)
    residuals = np.array([np.linalg.norm(c - (rotation @ lc + translation))
                          for c, lc in zip(centers, layout_centers)])
    mismatch = float(np.linalg.norm(bv) - np.linalg.norm(lv))
    return (base_table, residuals, mismatch, math.degrees(angle), float(np.mean(ranges)),
            level)


def save_camera_correction(path, base_link_cam, level, created):
    """Fold this measurement's camera correction (``level``, base_link frame) into the
    saved wrist camera correction (camera_link frame) that wrist_camera_tf publishes.
    The measurement used the current correction, so the new one composes onto it."""
    path = Path(path).expanduser()
    old = np.eye(3)
    if path.is_file():
        data = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
        old = quaternion_rotation(data['rotation_xyzw_camera_link'])
    step = base_link_cam.T @ level @ base_link_cam          # same rotation, camera_link frame
    total = old @ step
    angle = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(total) - 1) / 2))))
    path.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(path, {
        'rotation_xyzw_camera_link': [float(v) for v in rotation_quaternion(total)],
        'total_correction_deg': angle, 'created': created,
        'note': 'wrist RealSense mounting correction from the two table tags '
                '(table_to_base_aruco); published by ur7e wrist_camera_tf'})
    return angle


def buf_lookup(node, parent, child, timeout=3.0):
    """Rotation (3x3) of ``child`` in ``parent`` from TF (newest)."""
    buf = Buffer()
    TransformListener(buf, node)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        try:
            return tf_matrix(buf.lookup_transform(parent, child, Time()))[:3, :3]
        except TransformException:
            continue
    raise RuntimeError(f'no TF {parent} -> {child}')


def write_yaml(path, data):
    path = Path(path).expanduser().resolve()
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        staged.write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')
        staged.replace(path)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--layout', type=Path, required=True,
                        help='marker_layout.yaml with the measured tag positions (table frame)')
    parser.add_argument('--output', type=Path, required=True,
                        help='write the base_link -> table transform YAML here (arm.launch.py '
                             'table_registration)')
    parser.add_argument('--camera-pose', type=Path,
                        help='camera_pose.yaml from calibrate_extrinsics.py: also report the '
                             'overhead webcam in base_link')
    parser.add_argument('--samples', type=int, default=15)
    parser.add_argument('--timeout', type=float, default=30.0)
    parser.add_argument('--max-error', type=float, default=0.01,
                        help='largest allowed tag position error in meters (arm.launch.py '
                             'checks this too)')
    parser.add_argument('--free-tilt', action='store_true',
                        help='also estimate the table tilt (8-corner solve) instead of assuming '
                             'a level table; needs an exact wrist camera mounting angle')
    parser.add_argument('--camera-correction', type=Path,
                        default=Path('~/.ros/airhockey/wrist_camera_correction.yaml'),
                        help='level mode: save the wrist camera correction here (wrist_camera_tf '
                             'publishes it, so every node uses the corrected camera)')
    parser.add_argument('--no-camera-correction', action='store_true',
                        help="level mode: don't update the saved wrist camera correction")
    parser.add_argument('--max-level-correction', type=float, default=6.0,
                        help='refuse if levelling the tags needs a camera tilt above this (deg)')
    parser.add_argument('--base-frame', default='base_link')
    parser.add_argument('--image-topic', default=COLOR_TOPIC)
    parser.add_argument('--info-topic', default=INFO_TOPIC)
    args = parser.parse_args(remove_ros_args(sys.argv if argv is None else argv)[1:])

    try:
        layout = Layout.load(args.layout)
        overhead = None
        if args.camera_pose is not None:
            overhead = yaml.safe_load(args.camera_pose.expanduser().read_text(encoding='utf-8'))
            if overhead.get('parent_frame') != 'table':
                raise ValueError(f'{args.camera_pose} is not a table -> camera pose')
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as error:
        parser.error(str(error))

    rclpy.init(args=argv)
    node = rclpy.create_node('table_to_base_aruco')
    try:
        print(f'Looking for tags {layout.ids} on {args.image_topic} ...', flush=True)
        info, frames = collect(node, layout, args)
        extra = {}
        if args.free_tilt:
            base_table, err_px, err_m, distance = solve(layout, info, frames)
            rms, worst = float(np.sqrt(np.mean(err_m ** 2))), float(err_m.max())
            method = 'aruco_wrist_realsense'
            print(f'Tags at {distance:.2f} m from the camera; corner error {rms * 1000:.2f} mm '
                  f'RMS, {worst * 1000:.2f} mm max ({err_px.max():.2f} px).')
        else:
            base_table, err_m, mismatch, correction, distance, level = level_table(
                layout, info, frames)
            rms, worst = float(np.sqrt(np.mean(err_m ** 2))), float(err_m.max())
            method = 'aruco_wrist_realsense_level'
            extra = {'camera_level_correction_deg': correction, 'tag_distance_error': mismatch}
            print(f'Tags at {distance:.2f} m from the camera. Levelled the tags with a '
                  f'{correction:+.2f} deg camera tilt correction; tag spacing differs from the '
                  f'layout by {mismatch * 1000:+.1f} mm (position error {worst * 1000:.1f} mm).')
            if abs(correction) > args.max_level_correction:
                raise RuntimeError(
                    f'levelling needs a {correction:.1f} deg camera tilt (> '
                    f'{args.max_level_correction:.1f}): is a tag raised, or the wrist camera '
                    'loose? Use --free-tilt to measure the tilt instead.')
        tilt = math.degrees(math.acos(min(1.0, abs(base_table[2, 2]))))
        print(f'Table tilt vs base_link: {tilt:.1f} deg.')
        if tilt > 5.0:
            print('WARNING: the table looks tilted by more than 5 deg relative to base_link. '
                  'Check the tag layout (rotation_deg, which tag is which) and the wrist camera TF.')
        if worst > args.max_error:
            raise RuntimeError(f'largest corner error {worst * 1000:.1f} mm exceeds '
                               f'{args.max_error * 1000:.1f} mm. Check marker_side_m and the '
                               'tag positions in the layout, and that both tags lie flat.')
        result = pose_dict(base_table, args.base_frame, 'table',
                           fit_residual=rms, max_residual=worst,
                           method=method, camera_frame=frames[0][2], **extra,
                           marker_ids=list(layout.ids), samples=len(frames),
                           table_tilt_deg=tilt, created=time.strftime('%Y-%m-%d %H:%M:%S'))
        if overhead is not None:
            table_cam = to_matrix(quaternion_rotation(overhead['rotation_xyzw']),
                                  overhead['translation'])
            base_cam = base_table @ table_cam
            result['overhead_camera_in_base'] = pose_dict(
                base_cam, args.base_frame, overhead.get('child_frame', 'overhead_camera'))
            t = base_cam[:3, 3]
            print(f'Overhead webcam in {args.base_frame}: ({t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f}) m')
        if not args.free_tilt and not args.no_camera_correction:
            try:
                link = buf_lookup(node, args.base_frame, 'camera_link')
                total = save_camera_correction(args.camera_correction, link, level,
                                               result['created'])
                print(f'Wrist camera correction now {total:.2f} deg in total '
                      f'({args.camera_correction}); wrist_camera_tf republishes it.')
            except (RuntimeError, OSError, KeyError, ValueError) as error:
                print(f'WARNING: wrist camera correction not saved: {error}', file=sys.stderr)
        path = write_yaml(args.output, result)
        t = base_table[:3, 3]
        print(f'Table center in {args.base_frame}: ({t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f}) m. '
              f'Wrote {path}')
        print(f'Use it with: ros2 launch airhockey_bringup airhockey.launch.py ... '
              f'table_registration:={path}')
        return 0
    except (RuntimeError, ValueError, OSError, cv2.error) as error:
        print(f'table_to_base_aruco failed: {error}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    sys.exit(main())
