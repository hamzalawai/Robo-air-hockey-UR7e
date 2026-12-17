#!/usr/bin/python3
"""Calibrate the overhead camera from two ArUco markers with measured table poses."""

import argparse
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np
import yaml

# Shared with the ROS nodes: the webcam opener and the table ArUco layout/detector.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vision"))
from aruco_layout import Layout, make_detector, ordered_corners  # noqa: E402
from usb_camera import FPS, open_camera  # noqa: E402


# Marker positions are measured in the playing-surface frame (marker_layout.yaml, see
# vision/aruco_layout.py). +X points toward the opponent.

# TF parent and child. The camera uses optical axes (right, down, forward).
TABLE_FRAME = "table"
CAMERA_FRAME = "overhead_camera"

SAMPLE_COUNT = 15
SAMPLE_INTERVAL = 0.1
CAPTURE_TIMEOUT = 30.0

CALIBRATION_DIR = Path(__file__).resolve().parent
INTRINSICS_PATH = CALIBRATION_DIR / "intrinsics.yaml"
POSE_PATH = CALIBRATION_DIR / "camera_pose.yaml"
DEBUG_IMAGE_PATH = CALIBRATION_DIR / "camera_pose_debug.png"


def load_intrinsics():
    if not INTRINSICS_PATH.is_file():
        raise FileNotFoundError(f"Run calibrate_intrinsics.py to create {INTRINSICS_PATH}.")
    storage = cv2.FileStorage(str(INTRINSICS_PATH), cv2.FILE_STORAGE_READ)
    try:
        if not storage.isOpened():
            raise OSError(f"Could not open {INTRINSICS_PATH}.")
        matrix = storage.getNode("camera_matrix").mat()
        distortion = storage.getNode("distortion_coefficients").mat()
        size = (
            int(storage.getNode("image_width").real()),
            int(storage.getNode("image_height").real()),
        )
    finally:
        storage.release()

    if (
        matrix is None or matrix.shape != (3, 3) or not np.isfinite(matrix).all()
        or distortion is None or not np.isfinite(distortion).all() or min(size) <= 0
    ):
        raise ValueError(f"Invalid camera intrinsics in {INTRINSICS_PATH}.")
    return matrix, distortion, size


def collect_samples(image_size, marker_ids, device="auto", dictionary="DICT_4X4_50"):
    detect = make_detector(dictionary)
    capture = open_camera(device, image_size[0], image_size[1], FPS)
    try:

        print(f"Collecting {SAMPLE_COUNT} frames with ArUco IDs {marker_ids}.", flush=True)
        samples = []
        deadline = time.monotonic() + CAPTURE_TIMEOUT
        while time.monotonic() < deadline:
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError("The USB webcam stopped delivering frames.")
            height, width = frame.shape[:2]
            if (width, height) != image_size:
                raise ValueError(
                    f"Camera delivered {width}x{height}, but intrinsics are for "
                    f"{image_size[0]}x{image_size[1]}."
                )

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = detect(gray)
            found = ordered_corners(corners, ids, marker_ids)
            if found is not None:
                samples.append(found)
                if len(samples) == SAMPLE_COUNT:
                    return np.asarray(samples, dtype=np.float64), frame

            time.sleep(SAMPLE_INTERVAL)

        raise RuntimeError(
            f"Collected {len(samples)}/{SAMPLE_COUNT} frames in {CAPTURE_TIMEOUT:g} seconds. "
            f"Keep both markers (IDs {marker_ids}) visible to the camera."
        )
    finally:
        capture.release()


def estimate_pose(object_points, samples, matrix, distortion, puck_thickness):
    # Use one median pixel location for each of the eight corners.
    image_points = np.median(samples, axis=0)
    ok, rvec, tvec = cv2.solvePnP(
        object_points, image_points, matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok or not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
        raise RuntimeError("solvePnP could not estimate a finite camera pose.")

    rotation, _ = cv2.Rodrigues(rvec)
    # solvePnP maps table points into the optical frame. Invert it for the
    # camera's position and orientation expressed in the table frame (ROS TF).
    translation = -rotation.T @ tvec.ravel()
    depths = (object_points @ rotation.T + tvec.ravel())[:, 2]
    if translation[2] <= max(float(object_points[:, 2].max()), puck_thickness) or np.any(depths <= 0):
        raise RuntimeError("Estimated camera pose is inconsistent with an overhead camera.")

    inverse_rvec = -rvec.ravel()
    angle = float(np.linalg.norm(inverse_rvec))
    quaternion = [0.0, 0.0, 0.0, 1.0]
    if angle > 0:
        xyz = inverse_rvec * (math.sin(angle / 2) / angle)
        quaternion = [*xyz.tolist(), math.cos(angle / 2)]

    projected, _ = cv2.projectPoints(object_points, rvec, tvec, matrix, distortion)
    residuals = samples - projected.reshape(8, 2)
    rms = float(np.sqrt(np.mean(np.sum(residuals**2, axis=-1))))
    if not math.isfinite(rms):
        raise RuntimeError("Reprojection error is invalid.")

    pose = {
        "parent_frame": TABLE_FRAME,
        "child_frame": CAMERA_FRAME,
        "translation": translation.tolist(),  # Camera origin [x, y, z] in meters.
        "rotation_xyzw": quaternion,
        "convention": "playing_surface_center",
        "puck_plane_z": puck_thickness,
        "rms_reprojection_error_px": rms,
    }
    return pose, rvec, tvec


def calibrate(layout, max_error_px, device="auto"):
    matrix, distortion, image_size = load_intrinsics()
    layout = Layout(layout)
    marker_ids, side, thickness = layout.ids, layout.side, layout.puck_thickness
    object_points = layout.object_points
    samples, debug_image = collect_samples(image_size, marker_ids, device, layout.dictionary)
    pose, rvec, tvec = estimate_pose(object_points, samples, matrix, distortion, thickness)
    pose["image_size"] = list(image_size)
    pose["marker_ids"] = list(marker_ids)
    pose["marker_centers_px"] = np.median(samples, axis=0).reshape(2, 4, 2).mean(axis=1).tolist()
    rms = pose["rms_reprojection_error_px"]
    print(f"RMS reprojection error across {len(samples)} frames: {rms:.3f} pixels", flush=True)
    if rms > max_error_px:
        raise ValueError(f"Reprojection error exceeds {max_error_px:g} pixels. Check the layout.")

    # The returned image is the last accepted frame, so use its actual detections.
    corners = samples[-1].astype(np.float32).reshape(2, 1, 4, 2)
    cv2.aruco.drawDetectedMarkers(debug_image, list(corners), np.array(marker_ids, dtype=np.int32))
    cv2.drawFrameAxes(debug_image, matrix, distortion, rvec, tvec, 1.5 * side)

    with TemporaryDirectory(dir=CALIBRATION_DIR) as temp_dir:
        temp_debug = Path(temp_dir) / DEBUG_IMAGE_PATH.name
        temp_pose = Path(temp_dir) / POSE_PATH.name
        if not cv2.imwrite(str(temp_debug), debug_image):
            raise OSError(f"Could not save {DEBUG_IMAGE_PATH}.")
        temp_pose.write_text(yaml.safe_dump(pose, sort_keys=False), encoding="utf-8")
        temp_debug.replace(DEBUG_IMAGE_PATH)
        temp_pose.replace(POSE_PATH)

    print(f"Saved pose to {POSE_PATH} and debug image to {DEBUG_IMAGE_PATH}.", flush=True)
    return pose


def publish_pose(pose):
    if not isinstance(pose, dict):
        raise ValueError("Expected a camera pose mapping.")
    parent, child = pose["parent_frame"], pose["child_frame"]
    if not all(isinstance(frame, str) and frame.strip() for frame in (parent, child)):
        raise ValueError("Pose must have nonempty parent_frame and child_frame values.")
    if parent == child:
        raise ValueError("The parent and child TF frames must be distinct.")

    translation = np.asarray(pose["translation"], dtype=np.float64)
    rotation = np.asarray(pose["rotation_xyzw"], dtype=np.float64)
    if translation.shape != (3,) or not np.isfinite(translation).all():
        raise ValueError("Pose translation must have three finite components.")
    if rotation.shape != (4,) or not math.isclose(
        float(np.linalg.norm(rotation)), 1.0, abs_tol=1e-6
    ):
        raise ValueError("Pose rotation_xyzw must be a unit quaternion.")

    try:
        import rclpy
        from geometry_msgs.msg import TransformStamped
        from rclpy.executors import ExternalShutdownException
        from tf2_ros import StaticTransformBroadcaster
    except ImportError as error:
        raise RuntimeError("Source /opt/ros/humble/setup.bash (in the ros2 distrobox) first.") from error

    rclpy.init(args=[])
    try:
        node = rclpy.create_node("calibrate_extrinsics")
        try:
            message = TransformStamped()
            message.header.stamp = node.get_clock().now().to_msg()
            message.header.frame_id = parent
            message.child_frame_id = child
            position = message.transform.translation
            position.x, position.y, position.z = translation.tolist()
            orientation = message.transform.rotation
            orientation.x, orientation.y, orientation.z, orientation.w = rotation.tolist()

            broadcaster = StaticTransformBroadcaster(node)
            broadcaster.sendTransform(message)
            print(
                f"Publishing {parent} -> {child} on /tf_static. Press Ctrl+C to stop.",
                flush=True,
            )
            rclpy.spin(node)
        finally:
            node.destroy_node()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path, help="YAML containing measured marker and puck geometry.")
    parser.add_argument("--max-error-px", type=float, default=2.0)
    parser.add_argument("--device", default="auto",
                        help="webcam device: auto (by-id name), 0, /dev/video0, ...")
    parser.add_argument("--publish", action="store_true", help="Broadcast TF after saving the files.")
    parser.add_argument(
        "--publish-saved", action="store_true",
        help="Publish camera_pose.yaml without opening the camera.",
    )
    args = parser.parse_args()
    if not args.publish_saved and args.layout is None:
        parser.error("--layout is required for calibration")
    if not 0 < args.max_error_px < math.inf:
        parser.error("--max-error-px must be positive and finite")

    try:
        if args.publish_saved:
            pose = yaml.safe_load(POSE_PATH.read_text(encoding="utf-8"))
        else:
            layout = yaml.safe_load(args.layout.read_text(encoding="utf-8"))
            pose = calibrate(layout, args.max_error_px, args.device)
        if args.publish or args.publish_saved:
            publish_pose(pose)
    except KeyboardInterrupt:
        return 130
    except (
        cv2.error, OSError, RuntimeError, ValueError, TypeError, KeyError, yaml.YAMLError
    ) as error:
        print(f"Camera extrinsics failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
