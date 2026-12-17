import math

import cv2
import numpy as np
import pytest

from vision.aruco_layout import Layout
from vision.auto_calibration import AutoCalibrator, pose_change, pose_from_pnp
from vision.homography import CameraCalibration, plane_homography

LAYOUT = Layout({'marker_side_m': 0.06, 'rail_height_m': 0.02, 'puck_thickness_m': 0.0027,
                 'markers': [{'id': 0, 'center_xy_m': [-0.24, -0.233], 'rotation_deg': 0},
                             {'id': 1, 'center_xy_m': [0.24, 0.233], 'rotation_deg': -90}]})
MATRIX = np.array([[1400.0, 0, 960], [0, 1400.0, 540], [0, 0, 1]])
DIST = np.zeros(5)
# camera ~0.8 m above the table centre, looking straight down (optical z = table -z)
DOWN = cv2.Rodrigues(np.array([math.pi, 0.0, 0.0]))[0]


def render(camera_xyz):
    """Grey image of the two tags seen by a downward camera at camera_xyz (table frame)."""
    rvec = cv2.Rodrigues(DOWN)[0]
    tvec = -DOWN @ np.asarray(camera_xyz, float)
    pixels, _ = cv2.projectPoints(LAYOUT.object_points, rvec, tvec, MATRIX, DIST)
    pixels = pixels.reshape(8, 2)
    image = np.full((1080, 1920, 3), 200, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for k, marker_id in enumerate(LAYOUT.ids):
        tag = cv2.aruco.drawMarker(dictionary, marker_id, 300) if hasattr(cv2.aruco, 'drawMarker') \
            else cv2.aruco.generateImageMarker(dictionary, marker_id, 300)
        tag = cv2.copyMakeBorder(tag, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
        source = np.float32([[60, 60], [360, 60], [360, 360], [60, 360]])
        warp = cv2.getPerspectiveTransform(source, np.float32(pixels[4 * k:4 * k + 4]))
        quad = cv2.warpPerspective(cv2.cvtColor(tag, cv2.COLOR_GRAY2BGR), warp, (1920, 1080),
                                   flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        mask = cv2.warpPerspective(np.full((420, 420), 255, np.uint8), warp, (1920, 1080))
        image[mask > 0] = quad[mask > 0]
    return image


def calibration_at(camera_xyz):
    rvec = cv2.Rodrigues(DOWN)[0]
    t, q = pose_from_pnp(rvec, -DOWN @ np.asarray(camera_xyz, float), LAYOUT.object_points, 0.0027)
    pose = {'child_frame': 'overhead_camera', 'translation': t, 'rotation_xyzw': q,
            'puck_plane_z': 0.0027, 'rms_reprojection_error_px': 0.0}
    return CameraCalibration(MATRIX, DIST, (1920, 1080), pose,
                             plane_homography(MATRIX, t, q, 0.0027))


def table_error(cal, camera_xyz):
    """Largest error (m) of table points measured through ``cal``, seen from camera_xyz.
    (Two coplanar tags straight below pin down the camera's x/y position only to a few mm
    because a small tilt looks like a small shift, but table points come out right.)"""
    points = np.array([[x, y, 0.0027] for x in (-0.35, 0, 0.35) for y in (-0.17, 0, 0.17)])
    pixels = cv2.projectPoints(points, cv2.Rodrigues(DOWN)[0], -DOWN @ np.asarray(camera_xyz, float),
                               MATRIX, DIST)[0].reshape(-1, 2)
    return max(math.dist(cal.measurements(u, v, 10)[:2], p[:2]) for (u, v), p in zip(pixels, points))


def test_follows_a_bumped_camera():
    start, bumped = (0.0, 0.0, 0.8), (0.05, -0.03, 0.8)
    auto = AutoCalibrator(LAYOUT, calibration_at((0.1, 0.1, 0.7)), window=5)
    for _ in range(3):
        cal = auto.add_frame(render(start))
    assert len(auto.samples) == 3
    assert cal.pose['translation'] == pytest.approx(start, abs=0.01)
    assert table_error(cal, start) < 0.002
    cal = auto.add_frame(render(bumped))
    assert len(auto.samples) == 1                       # jump: old sightings dropped
    assert cal.pose['translation'] == pytest.approx(bumped, abs=0.01)
    assert table_error(cal, bumped) < 0.002
    assert table_error(calibration_at(start), bumped) > 0.03   # the stale one is way off
    assert pose_change(calibration_at(start), cal)[0] > 0.04


def test_no_tags_no_update():
    auto = AutoCalibrator(LAYOUT, calibration_at((0, 0, 0.8)))
    assert auto.add_frame(np.full((1080, 1920, 3), 200, np.uint8)) is None
    assert auto.last_error == 'both tags not visible'


def test_webcam_previews_then_tracks_with_a_verified_pose_without_a_camera_device():
    rclpy = pytest.importorskip('rclpy')
    from pathlib import Path
    from unittest.mock import Mock
    from rclpy.parameter import Parameter
    from rclpy.time import Time
    from vision.puck_tracker_node import PuckTracker

    src = Path(__file__).resolve().parents[2]
    config = src / 'airhockey_bringup/config'
    calibration = src / 'vision/calibration'
    rclpy.init(args=['--ros-args', '--params-file', str(config / 'table.yaml'),
                     '--params-file', str(config / 'vision.yaml'),
                     '-p', 'tracking_enabled:=false',
                     '-p', f'intrinsics_path:={calibration / "intrinsics.yaml"}',
                     '-p', f'camera_pose_path:={calibration / "camera_pose.yaml"}'])
    node = PuckTracker()
    try:
        node.state_pub = Mock()
        node.raw_pub = Mock()
        node.debug_pub = Mock()
        node.debug_pub.get_subscription_count.return_value = 1
        node.calibration_pub = Mock()
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        x, y = node.calibration.project([(0., 0., .0027)])[0]
        cv2.circle(frame, (round(x), round(y)), 40, (0, 190, 0), -1)

        node.on_frame(frame, Time(nanoseconds=1))
        preview = node.debug_pub.publish.call_args.args[0]
        assert (preview.width, preview.height) == (960, 540)
        assert preview.header.frame_id == node.calibration.pose['child_frame']
        assert preview.header.stamp.nanosec == 1 and preview.encoding == 'bgr8'
        assert bytes(preview.data) == cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA).tobytes()
        node.state_pub.publish.assert_not_called()
        node.raw_pub.publish.assert_not_called()
        assert node.set_parameters([Parameter('tracking_enabled', value=True)])[0].successful

        def observe(n):
            node.on_frame(frame, Time(nanoseconds=n * 33_000_000))
            return node.state_pub.publish.call_args.args[0]

        assert observe(1).status == node.filter.LOST
        node._pending_pose = node.calibration  # accepted two-tag fit from the worker
        for i in range(2, 5):
            state = observe(i)
        assert node.calibration_pub.publish.call_count == 1
        assert state.status == state.STATUS_TRACKING
        node._pending_pose = node.calibration
        assert observe(5).status == state.STATUS_TRACKING
        node._invalidate_pose = True
        assert observe(6).status == state.STATUS_LOST
        assert not node.calibration_pub.publish.call_args.args[0].valid
        node._pending_pose = node.calibration
        assert observe(7).status == node.filter.ACQUIRING
        assert node.calibration_pub.publish.call_args.args[0].valid
    finally:
        rclpy.shutdown()
        node.destroy_node()
