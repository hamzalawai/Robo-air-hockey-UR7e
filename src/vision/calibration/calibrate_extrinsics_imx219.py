#!/usr/bin/python3
"""Calibrate the IMX219's pose above the table from the two ArUco tags (on the Jetson).

The IMX219 counterpart of calibrate_extrinsics.py: same marker_layout.yaml, same 15-frame
median and the same camera_pose.yaml format, written to calibration/camera_pose_imx219.yaml
(+ camera_pose_imx219_debug.png). The tracker keeps this pose up to date from the tags
while it runs (auto calibration), so this is only needed once per mount.

    python3 src/vision/calibration/calibrate_extrinsics_imx219.py
    python3 src/vision/calibration/calibrate_extrinsics_imx219.py --image ~/imx219_frame.jpg   # one saved frame
"""

import argparse
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np
import yaml

CALIBRATION_DIR = Path(__file__).resolve().parent
REPO = CALIBRATION_DIR.parents[2]
sys.path.insert(0, str(CALIBRATION_DIR.parent))          # the vision package
from vision.aruco_layout import Layout, make_detector, ordered_corners, solve_pose  # noqa: E402
from vision.auto_calibration import pose_from_pnp  # noqa: E402

INTRINSICS_PATH = CALIBRATION_DIR / 'intrinsics_imx219.yaml'
POSE_PATH = CALIBRATION_DIR / 'camera_pose_imx219.yaml'
LAYOUT_PATH = CALIBRATION_DIR / 'marker_layout.yaml'
CAMERA_CONFIG = REPO / 'src' / 'airhockey_bringup' / 'config' / 'camera_imx219.yaml'
SAMPLE_COUNT, SAMPLE_INTERVAL, CAPTURE_TIMEOUT = 15, 0.1, 30.0


def load_intrinsics(path):
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    try:
        if not storage.isOpened():
            raise FileNotFoundError(f'Run calibrate_intrinsics_imx219.py to create {path}.')
        matrix = storage.getNode('camera_matrix').mat()
        distortion = storage.getNode('distortion_coefficients').mat()
        size = (int(storage.getNode('image_width').real()), int(storage.getNode('image_height').real()))
    finally:
        storage.release()
    if matrix is None or matrix.shape != (3, 3) or distortion is None or min(size) <= 0:
        raise ValueError(f'Invalid camera intrinsics in {path}.')
    return matrix, distortion, size


def gray_of(image):
    return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY)


def collect_samples(p, size, layout):
    from vision.camera_imx219 import open_capture        # Jetson only (GStreamer)
    detect = make_detector(layout.dictionary)
    capture = open_capture(p)
    try:
        print(f'Collecting {SAMPLE_COUNT} frames with ArUco IDs {layout.ids} from '
              f'{capture.description}.', flush=True)
        samples, deadline, image = [], time.monotonic() + CAPTURE_TIMEOUT, None
        while time.monotonic() < deadline:
            image = capture.read().image
            if image.shape[1::-1] != size:
                raise ValueError(f'Camera delivered {image.shape[1]}x{image.shape[0]}, but the '
                                 f'intrinsics are for {size[0]}x{size[1]}.')
            corners, ids, _ = detect(gray_of(image))
            found = ordered_corners(corners, ids, layout.ids)
            if found is not None:
                samples.append(found)
                if len(samples) == SAMPLE_COUNT:
                    return np.asarray(samples, np.float64), image
            time.sleep(SAMPLE_INTERVAL)
        raise RuntimeError(f'Collected {len(samples)}/{SAMPLE_COUNT} frames in {CAPTURE_TIMEOUT:g} s. '
                           f'Keep both tags (IDs {layout.ids}) in view.')
    finally:
        capture.release()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--layout', type=Path, default=LAYOUT_PATH)
    parser.add_argument('--intrinsics', type=Path, default=INTRINSICS_PATH)
    parser.add_argument('--output', type=Path, default=POSE_PATH)
    parser.add_argument('--max-error-px', type=float, default=2.0)
    parser.add_argument('--image', type=Path, help='use one saved frame instead of the camera')
    parser.add_argument('--camera-config', default=str(CAMERA_CONFIG))
    parser.add_argument('-p', '--param', action='append', default=[], metavar='NAME=VALUE')
    args = parser.parse_args(argv)
    try:
        matrix, distortion, size = load_intrinsics(args.intrinsics)
        layout = Layout.load(args.layout)
        if args.image is not None:
            image = cv2.imread(str(args.image.expanduser()), cv2.IMREAD_COLOR)
            if image is None or image.shape[1::-1] != size:
                raise ValueError(f'{args.image} is unreadable or not {size[0]}x{size[1]}.')
            corners, ids, _ = make_detector(layout.dictionary)(gray_of(image))
            found = ordered_corners(corners, ids, layout.ids)
            if found is None:
                raise RuntimeError(f'Both tags (IDs {layout.ids}) are not visible in {args.image}.')
            samples = found[None].astype(np.float64)
        else:
            from vision.camera_imx219 import CAMERA_DEFAULTS, load_params, parse_overrides
            p = {**CAMERA_DEFAULTS, **load_params([args.camera_config], 'jetson_tracker_imx219')}
            p.update(parse_overrides(args.param))
            samples, image = collect_samples(p, size, layout)

        image_points = np.median(samples, axis=0)
        rvec, tvec, _ = solve_pose(layout.object_points, image_points, matrix, distortion)
        translation, quaternion = pose_from_pnp(rvec, tvec, layout.object_points, layout.puck_thickness)
        projected, _ = cv2.projectPoints(layout.object_points, rvec, tvec, matrix, distortion)
        rms = float(np.sqrt(np.mean(np.sum((samples - projected.reshape(8, 2)) ** 2, axis=-1))))
        print(f'RMS reprojection error across {len(samples)} frames: {rms:.3f} pixels', flush=True)
        if not math.isfinite(rms) or rms > args.max_error_px:
            raise ValueError(f'Reprojection error exceeds {args.max_error_px:g} pixels. Check the layout.')
        pose = {
            'parent_frame': 'table', 'child_frame': 'overhead_camera',
            'translation': list(translation), 'rotation_xyzw': list(quaternion),
            'convention': 'playing_surface_center', 'puck_plane_z': layout.puck_thickness,
            'rms_reprojection_error_px': rms, 'image_size': list(size),
            'marker_ids': list(layout.ids),
            'marker_centers_px': image_points.reshape(2, 4, 2).mean(axis=1).tolist(),
            'camera': 'IMX219 on the Jetson',
        }
        debug = image if image.shape[2] == 3 else cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        debug = np.ascontiguousarray(debug)
        corners = samples[-1].astype(np.float32).reshape(2, 1, 4, 2)
        cv2.aruco.drawDetectedMarkers(debug, list(corners), np.array(layout.ids, np.int32))
        cv2.drawFrameAxes(debug, matrix, distortion, rvec, tvec, 1.5 * layout.side)
        debug_path = args.output.with_name(args.output.stem + '_debug.png')
        with TemporaryDirectory(dir=args.output.parent) as temp_dir:
            temp_pose, temp_debug = Path(temp_dir) / args.output.name, Path(temp_dir) / debug_path.name
            temp_pose.write_text(yaml.safe_dump(pose, sort_keys=False), encoding='utf-8')
            if not cv2.imwrite(str(temp_debug), debug):
                raise OSError(f'Could not save {debug_path}.')
            temp_debug.replace(debug_path)
            temp_pose.replace(args.output)
        height = translation[2]
        print(f'Camera {height:.3f} m above the table centre plane. Saved {args.output} and {debug_path}.')
    except KeyboardInterrupt:
        return 130
    except (cv2.error, OSError, RuntimeError, ValueError, KeyError, yaml.YAMLError) as error:
        print(f'Camera extrinsics failed: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
