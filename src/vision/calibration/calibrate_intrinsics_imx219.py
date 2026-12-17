#!/usr/bin/python3
r"""Calibrate the IMX219-130's lens (1280x720) from a checkerboard. No display needed.

The IMX219 counterpart of calibrate_intrinsics.py (same board, same view checks, imported
from it). Two differences for the 130-degree lens:
  * the rational distortion model (8 coefficients) by default: the 5-coefficient model
    cannot follow a wide lens out to the corners (--model standard to compare);
  * it writes calibration/intrinsics_imx219.yaml, never the webcam's intrinsics.yaml.

Live, on the Jetson (grabs sharp, varied views, saves them to calibration/images_imx219/):
    python3 src/vision/calibration/calibrate_intrinsics_imx219.py
Offline, from saved photos at 1280x720 (Jetson, lab PC or Windows; no camera opened):
    python3 src/vision/calibration/calibrate_intrinsics_imx219.py --images src/vision/calibration/images_imx219

Move the board through the centre, the edges and especially the CORNERS (where a wide lens
distorts most) at different distances and tilts. The camera.* settings come from
src/airhockey_bringup/config/camera_imx219.yaml; the capture size must be the tracking size.
"""

import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np

CALIBRATION_DIR = Path(__file__).resolve().parent
REPO = CALIBRATION_DIR.parents[2]
sys.path.insert(0, str(CALIBRATION_DIR))                  # calibrate_intrinsics (board checks)
sys.path.insert(0, str(CALIBRATION_DIR.parent))           # the vision package
import calibrate_intrinsics as board  # noqa: E402

OUTPUT_PATH = CALIBRATION_DIR / 'intrinsics_imx219.yaml'
IMAGE_DIR = CALIBRATION_DIR / 'images_imx219'
CAMERA_CONFIG = REPO / 'src' / 'airhockey_bringup' / 'config' / 'camera_imx219.yaml'
TARGET_VIEWS = 30


def collect_views(p, target_views, image_dir):
    from vision.camera_imx219 import open_capture        # Jetson only (GStreamer)
    capture = open_capture(p)
    try:
        image_dir.mkdir(exist_ok=True)
        run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        print(f'Collecting {target_views} views of a {board.BOARD_SIZE[0]} x {board.BOARD_SIZE[1]} '
              f'inner-corner checkerboard with {board.SQUARE_SIZE_MM:g} mm squares from '
              f'{capture.description}.', flush=True)
        print('Cover the centre, edges and corners at different distances and tilts.', flush=True)
        image_points, accepted, next_detection, next_status = [], [], 0.0, 0.0
        while len(image_points) < target_views:
            frame = capture.read()
            now = time.monotonic()
            if now < next_detection:
                continue
            next_detection = now + 0.2
            image = frame.image
            if image.ndim == 3 and image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            corners, pose, status = board.inspect_checkerboard(gray, accepted)
            if corners is None:
                if now >= next_status:
                    print(f'[{len(image_points)}/{target_views}] {status}', flush=True)
                    next_status = now + 3.0
                continue
            path = image_dir / f'{run_id}_{len(image_points) + 1:02d}.png'
            if not cv2.imwrite(str(path), image):
                raise OSError(f'Could not save {path}.')
            image_points.append(corners)
            accepted.append(pose)
            print(f'[{len(image_points)}/{target_views}] Saved {path.name}', flush=True)
            next_detection = time.monotonic() + 0.6
            next_status = next_detection
        return image_points, (gray.shape[1], gray.shape[0])
    finally:
        capture.release()


def save_intrinsics(path, image_size, rms, matrix, distortion):
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        temp = Path(temp_dir) / path.name
        storage = cv2.FileStorage(str(temp), cv2.FILE_STORAGE_WRITE)
        try:
            if not storage.isOpened():
                raise OSError(f'Could not write {path}.')
            storage.write('image_width', image_size[0])
            storage.write('image_height', image_size[1])
            storage.write('rms_reprojection_error', rms)
            storage.write('camera_matrix', matrix)
            storage.write('distortion_coefficients', distortion)
        finally:
            storage.release()
        temp.replace(path)


def field_of_view(matrix, distortion, size):
    """Horizontal / vertical / diagonal field of view (degrees) through the image edges."""
    w, h = size
    edges = np.array([[[0, h / 2]], [[w - 1, h / 2]], [[w / 2, 0]], [[w / 2, h - 1]],
                      [[0, 0]], [[w - 1, h - 1]]], dtype=np.float64)
    rays = cv2.undistortPoints(edges, matrix, distortion).reshape(-1, 2)
    angle = [math.degrees(math.atan(math.hypot(*r))) for r in rays]
    return angle[0] + angle[1], angle[2] + angle[3], angle[4] + angle[5]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--images', type=Path, help='calibrate from photos in this folder')
    parser.add_argument('--model', choices=['rational', 'standard'], default='rational')
    parser.add_argument('--views', type=int, default=TARGET_VIEWS)
    parser.add_argument('--output', type=Path, default=OUTPUT_PATH)
    parser.add_argument('--camera-config', default=str(CAMERA_CONFIG))
    parser.add_argument('-p', '--param', action='append', default=[], metavar='NAME=VALUE',
                        help='camera.* override, e.g. -p camera.sensor_id=1')
    args = parser.parse_args(argv)
    try:
        if args.images is not None:
            image_points, image_size = board.views_from_images(args.images)
        else:
            from vision.camera_imx219 import CAMERA_DEFAULTS, load_params, parse_overrides
            p = {**CAMERA_DEFAULTS, **load_params([args.camera_config], 'jetson_tracker_imx219')}
            p.update(parse_overrides(args.param))
            image_points, image_size = collect_views(p, args.views, IMAGE_DIR)
        grid = np.zeros((board.BOARD_SIZE[0] * board.BOARD_SIZE[1], 3), np.float32)
        grid[:, :2] = np.mgrid[:board.BOARD_SIZE[0], :board.BOARD_SIZE[1]].T.reshape(-1, 2)
        grid *= board.SQUARE_SIZE_MM
        flags = cv2.CALIB_RATIONAL_MODEL if args.model == 'rational' else 0
        rms, matrix, distortion, _, _ = cv2.calibrateCamera(
            [grid] * len(image_points), image_points, image_size, None, None, flags=flags)
        if not all(np.isfinite(v).all() for v in (rms, matrix, distortion)):
            raise RuntimeError('Calibration produced invalid values. Try more varied board tilts.')
        save_intrinsics(args.output, image_size, rms, matrix, distortion)
        hfov, vfov, dfov = field_of_view(matrix, distortion, image_size)
        print(f'RMS reprojection error: {rms:.4f} pixels over {len(image_points)} views '
              f'({args.model} model)')
        print(f'Field of view at {image_size[0]}x{image_size[1]}: {hfov:.0f} x {vfov:.0f} deg '
              f'(diagonal {dfov:.0f}). Check that the whole table and both tags are in view.')
        print(f'Saved intrinsics to {args.output}')
    except KeyboardInterrupt:
        print('\nCalibration stopped. Captured images are kept.', file=sys.stderr)
        return 130
    except (cv2.error, OSError, RuntimeError, ValueError) as error:
        print(f'Calibration failed: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
