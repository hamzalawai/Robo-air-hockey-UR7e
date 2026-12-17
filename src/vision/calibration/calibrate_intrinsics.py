#!/usr/bin/python3
r"""Calibrate the overhead USB webcam's lens (1920x1080) from a checkerboard. No display needed.

Live (Linux, lab PC): grabs sharp, varied views from the webcam, saves them to
calibration/images/ and calibrates:
    python3 src/vision/calibration/calibrate_intrinsics.py

Offline (Linux or Windows): calibrate from photos you already took at 1920x1080
with the same focus/zoom (no camera opened, no ROS needed):
    python3 src/vision/calibration/calibrate_intrinsics.py --images src/vision/calibration/images
    python  src\vision\calibration\calibrate_intrinsics_windows.py

Writes calibration/intrinsics.yaml (OpenCV YAML: camera_matrix, distortion_coefficients,
image_width, image_height, rms_reprojection_error).
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np


# Checkerboard settings. Our printed board has 9 x 6 SQUARES of 23 mm, i.e. 8 x 5
# inner corners (the intersections OpenCV finds). Count again if you print a new one.
INNER_CORNERS_ACROSS = 8
INNER_CORNERS_DOWN = 5
SQUARE_SIZE_MM = 23.0

TARGET_VIEWS = 25
MIN_VIEWS = 3                     # offline mode: fewest usable photos to calibrate from
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MIN_SQUARE_PIXELS = 12
MIN_LAPLACIAN_VARIANCE = 100.0
# Minimum RMS displacement of the four outer inner corners, as a fraction
# of the image diagonal, relative to every previously accepted view.
MIN_POSE_DISTANCE = 0.05

BOARD_SIZE = (INNER_CORNERS_ACROSS, INNER_CORNERS_DOWN)
OUTPUT_DIR = Path(__file__).resolve().parent
IMAGE_DIR = OUTPUT_DIR / "images"


def inspect_checkerboard(gray, accepted_poses):
    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_FAST_CHECK
    )
    found, corners = cv2.findChessboardCorners(gray, BOARD_SIZE, flags)
    if not found:
        return None, None, "Show the full checkerboard to the camera."

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)

    across, down = BOARD_SIZE
    grid = corners.reshape(down, across, 2)
    outline = np.array([grid[0, 0], grid[0, -1], grid[-1, -1], grid[-1, 0]])
    edge_lengths = np.linalg.norm(np.roll(outline, -1, axis=0) - outline, axis=1)
    square_sizes = edge_lengths / [across - 1, down - 1, across - 1, down - 1]
    if square_sizes.min() < MIN_SQUARE_PIXELS:
        return None, None, "Bring the board closer or reduce its tilt."

    # Exclude background texture from the sharpness measurement.
    polygon = np.rint(outline).astype(np.int32)
    x, y, width, height = cv2.boundingRect(polygon)
    board = gray[y:y + height, x:x + width]
    mask = np.zeros_like(board)
    cv2.fillConvexPoly(mask, (polygon - [x, y]).astype(np.int32), 255)
    laplacian = cv2.Laplacian(board, cv2.CV_32F)
    _, deviation = cv2.meanStdDev(laplacian, mask=mask)
    if deviation.item() ** 2 < MIN_LAPLACIAN_VARIANCE:
        return None, None, "Hold the board still for a sharp frame."

    pose = outline / np.hypot(*gray.shape)
    # OpenCV can reverse the grid order, or rotate a square grid by 90 degrees.
    rotation_step = 1 if across == down else 2
    for offset in range(0, 4, rotation_step):
        rotated_pose = np.roll(pose, offset, axis=0)
        for previous in accepted_poses:
            distance = np.sqrt(np.mean(np.sum((rotated_pose - previous) ** 2, axis=1)))
            if distance < MIN_POSE_DISTANCE:
                return None, None, "Move the board toward an edge, change distance, or tilt it."

    return corners, pose, ""


def collect_views(device):
    # Imported here so offline mode (and Windows) never needs the Linux camera code.
    sys.path.insert(0, str(OUTPUT_DIR.parent / "vision"))
    from usb_camera import open_camera

    capture = open_camera(device)
    try:
        image_dir = IMAGE_DIR
        image_dir.mkdir(exist_ok=True)
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        print(
            f"Collecting {TARGET_VIEWS} views of a {BOARD_SIZE[0]} x {BOARD_SIZE[1]} "
            f"inner-corner checkerboard with {SQUARE_SIZE_MM:g} mm squares.",
            flush=True,
        )
        print("Cover the center, edges, and corners at different distances and tilts.", flush=True)

        image_points = []
        accepted_poses = []
        next_detection = 0.0
        next_status = 0.0
        read_failures = 0
        while len(image_points) < TARGET_VIEWS:
            ok, frame = capture.read()
            if not ok or frame is None:
                read_failures += 1
                if read_failures >= 5:
                    raise RuntimeError("The USB webcam stopped delivering frames.")
                time.sleep(0.1)
                continue
            read_failures = 0

            now = time.monotonic()
            if now < next_detection:
                continue
            next_detection = now + 0.2
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, pose, status = inspect_checkerboard(gray, accepted_poses)
            if corners is None:
                if now >= next_status:
                    print(f"[{len(image_points)}/{TARGET_VIEWS}] {status}", flush=True)
                    next_status = now + 3.0
                continue

            view_number = len(image_points) + 1
            image_path = image_dir / f"{run_id}_{view_number:02d}.png"
            if not cv2.imwrite(str(image_path), frame):
                raise OSError(f"Could not save {image_path}.")
            image_points.append(corners)
            accepted_poses.append(pose)
            print(f"[{view_number}/{TARGET_VIEWS}] Saved {image_path.name}", flush=True)
            next_detection = time.monotonic() + 0.6
            next_status = next_detection

        return image_points, (gray.shape[1], gray.shape[0])
    finally:
        capture.release()


def views_from_images(image_dir):
    """Checkerboard corners from saved photos (all the same size). Works on Windows."""
    image_dir = Path(image_dir)
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Place checkerboard photos in {image_dir}.")
    image_points, accepted_poses, image_size = [], [], None
    for path in sorted(image_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        # Decode bytes so Windows paths with non-ASCII characters work too.
        try:
            data = np.fromfile(path, dtype=np.uint8)
            flags = cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION
            gray = cv2.imdecode(data, flags) if data.size else None
        except (cv2.error, OSError) as error:
            print(f"Skipping {path.name}: {error}")
            continue
        if gray is None:
            print(f"Skipping {path.name}: unreadable image.")
            continue
        size = gray.shape[::-1]
        if image_size is not None and size != image_size:
            raise ValueError(f"{path.name} is {size[0]}x{size[1]}, expected "
                             f"{image_size[0]}x{image_size[1]}. Use one webcam resolution.")
        image_size = size
        corners, pose, status = inspect_checkerboard(gray, accepted_poses)
        if corners is None:
            print(f"Skipping {path.name}: {status}")
            continue
        image_points.append(corners)
        accepted_poses.append(pose)
        print(f"Accepted {path.name} ({len(image_points)} views)")
    if len(image_points) < MIN_VIEWS:
        raise ValueError(
            f"Found {len(image_points)} usable views in {image_dir}. Need at least {MIN_VIEWS} "
            f"with {BOARD_SIZE[0]} x {BOARD_SIZE[1]} inner corners. Aim for 10-25 varied views.")
    return image_points, image_size


def save_intrinsics(image_size, rms, camera_matrix, distortion):
    output_path = OUTPUT_DIR / "intrinsics.yaml"
    with TemporaryDirectory(dir=OUTPUT_DIR) as temp_dir:
        temp_path = Path(temp_dir) / output_path.name
        storage = cv2.FileStorage(str(temp_path), cv2.FILE_STORAGE_WRITE)
        try:
            if not storage.isOpened():
                raise OSError(f"Could not write {output_path}.")
            storage.write("image_width", image_size[0])
            storage.write("image_height", image_size[1])
            storage.write("rms_reprojection_error", rms)
            storage.write("camera_matrix", camera_matrix)
            storage.write("distortion_coefficients", distortion)
        finally:
            storage.release()
        temp_path.replace(output_path)
    return output_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path,
                        help="calibrate from the photos in this folder instead of the live camera")
    parser.add_argument("--device", default="auto",
                        help="live mode: webcam device (auto, 0, /dev/video0, ...)")
    args = parser.parse_args(argv)
    try:
        if min(BOARD_SIZE) < 3 or not 0 < SQUARE_SIZE_MM < float("inf"):
            raise ValueError("Set at least three inner corners per side and a positive square size.")

        if args.images is not None:
            image_points, image_size = views_from_images(args.images)
        else:
            image_points, image_size = collect_views(args.device)
        object_grid = np.zeros((BOARD_SIZE[0] * BOARD_SIZE[1], 3), dtype=np.float32)
        object_grid[:, :2] = np.mgrid[:BOARD_SIZE[0], :BOARD_SIZE[1]].T.reshape(-1, 2)
        object_grid *= SQUARE_SIZE_MM

        rms, camera_matrix, distortion, _, _ = cv2.calibrateCamera(
            [object_grid] * len(image_points), image_points, image_size, None, None
        )
        if not all(np.isfinite(value).all() for value in (rms, camera_matrix, distortion)):
            raise RuntimeError("Calibration produced invalid values. Try more varied board tilts.")
        print(f"RMS reprojection error: {rms:.4f} pixels", flush=True)
        print(f"Saved intrinsics to {save_intrinsics(image_size, rms, camera_matrix, distortion)}")
    except KeyboardInterrupt:
        print("\nCalibration stopped. Captured images are kept.", file=sys.stderr)
        return 130
    except (cv2.error, OSError, RuntimeError, ValueError) as error:
        print(f"Calibration failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
