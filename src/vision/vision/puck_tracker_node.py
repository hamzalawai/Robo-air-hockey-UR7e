"""Capture the overhead USB webcam (1920x1080 MJPEG, 30 fps) and publish a table-frame puck track."""

import math
import json
from pathlib import Path
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from geometry_msgs.msg import Point, TransformStamped
from tf2_ros import StaticTransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from airhockey_msgs.msg import PuckDetection, PuckState, TableCalibration

from vision.aruco_layout import Layout
from vision.auto_calibration import AutoCalibrator, pose_change
from vision.calibration_node import calibration_message
from vision.homography import CameraCalibration
from vision.kalman import PuckKalmanFilter
from vision.puck_detector import PuckDetector
from vision.usb_camera import open_camera, set_controls
from vision.usb_camera_node import to_msg


class PuckTracker(Node):
    def __init__(self):
        super().__init__('puck_tracker_node')
        defaults = {
            'intrinsics_path': '', 'camera_pose_path': '', 'max_reprojection_error_px': 2.0,
            'camera.device': 'auto', 'camera.width': 1920, 'camera.height': 1080, 'camera.fps': 30,
            'camera.publish_images': False,
            'camera.power_line_hz': 0, 'camera.white_balance_k': 0, 'camera.exposure_100us': 0,
            'camera.gain': -1,
            # Re-measure the webcam pose from the two table tags while tracking (the
            # webcam gets bumped). Publishes table -> overhead_camera itself when on.
            'auto_calibration.enabled': True, 'auto_calibration.period': 1.0,
            'auto_calibration.window': 5, 'auto_calibration.jump_px': 3.0,
            'marker_layout_path': '',   # '' = marker_layout.yaml next to camera_pose_path
            'table_length': 0.0, 'table_width': 0.0, 'puck_radius': 0.0,
            'hsv_low': [45, 100, 55], 'hsv_high': [85, 255, 255],
            'min_radius_px': 3.0, 'max_radius_px': 60.0, 'min_fill': 0.52,
            'min_circularity': 0.55, 'size_ratio_min': 0.5, 'size_ratio_max': 2.5,
            'process_noise': 0.5, 'measurement_noise': 0.002,
            'lost_timeout': 0.20, 'acquire_samples': 3, 'wall_restitution': 1.0,
            'linear_drag': 0.0, 'wall_restitution_std': 0.0,
        }
        p = {name: self.declare_parameter(name, value).value for name, value in defaults.items()}
        self.length, self.width, self.radius = p['table_length'], p['table_width'], p['puck_radius']
        if not (0 < 2 * self.radius < min(self.length, self.width) < math.inf and
                0 < p['size_ratio_min'] < 1 < p['size_ratio_max'] < math.inf and
                0 < p['max_reprojection_error_px'] < math.inf):
            raise ValueError('set measured puck radius, table dimensions and calibration limits')
        if not (p['intrinsics_path'] and p['camera_pose_path']):
            raise ValueError('set paths to calibrated intrinsics.yaml and camera_pose.yaml')
        self.calibration = CameraCalibration.load(p['intrinsics_path'], p['camera_pose_path'],
                                                  p['max_reprojection_error_px'])
        width, height, fps = p['camera.width'], p['camera.height'], p['camera.fps']
        if self.calibration.size != (width, height) or fps < 1:
            raise ValueError(f'the capture mode {width}x{height} must match the measured '
                             f'intrinsics {self.calibration.size[0]}x{self.calibration.size[1]}')
        self.camera = (p['camera.device'], width, height, fps)
        # Fixed colour and exposure, so the puck's colour can't drift (0 / -1 = leave as is).
        controls = {}
        if p['camera.power_line_hz']:
            controls['power_line_frequency'] = {50: 1, 60: 2}[p['camera.power_line_hz']]
        if p['camera.white_balance_k']:
            controls['white_balance_automatic'] = 0
            controls['white_balance_temperature'] = p['camera.white_balance_k']
        if p['camera.exposure_100us']:
            controls['auto_exposure'] = 1
            controls['exposure_time_absolute'] = p['camera.exposure_100us']
        if p['camera.gain'] >= 0:
            controls['gain'] = p['camera.gain']
        self.controls = controls
        # The robot's play box is drawn from what play_box_markers publishes (the same
        # markers RViz shows over the RealSense image), so both views always match and
        # follow it live. Nothing is drawn while play_box_markers isn't running.
        self.box_pixels, self.box_edge, self.box_label = None, None, ''
        self.create_subscription(
            MarkerArray, '/ur7e/play_box_markers', self.on_play_box,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.tf_static = StaticTransformBroadcaster(self)
        self.auto = None
        self._latest_frame = None
        self._pose_verified = not p['auto_calibration.enabled']
        self._pending_pose = None
        self._invalidate_pose = False
        self._pose_lock = threading.Lock()
        if p['auto_calibration.enabled']:
            layout_path = p['marker_layout_path'] or str(
                Path(p['camera_pose_path']).expanduser().parent / 'marker_layout.yaml')
            self.auto = AutoCalibrator(Layout.load(layout_path), self.calibration,
                                       p['auto_calibration.window'], p['auto_calibration.jump_px'],
                                       p['max_reprojection_error_px'])
            self.auto_period = float(p['auto_calibration.period'])
            self.calibration_pub = self.create_publisher(
                TableCalibration, '/vision/table_calibration',
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
            threading.Thread(target=self.auto_calibration_loop, daemon=True).start()
        self.detector = PuckDetector(p['hsv_low'], p['hsv_high'], p['min_radius_px'],
                                     p['max_radius_px'], p['min_fill'], p['min_circularity'])
        # Accepted blob size on the table, as a fraction of the puck radius (by blob area).
        self.size_range = (p['size_ratio_min'] * self.radius, p['size_ratio_max'] * self.radius)
        self.filter = PuckKalmanFilter(p['process_noise'], p['measurement_noise'], p['lost_timeout'],
                                       p['acquire_samples'], p['wall_restitution'],
                                       p['linear_drag'], p['wall_restitution_std'])
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.state_pub = self.create_publisher(PuckState, '/vision/puck_state', qos)
        self.declare_parameter('tracking_enabled', True)
        self.declare_parameter('trace_timing', False)
        self.timing_pub = self.create_publisher(String, '/airhockey/timing', 20)
        self.raw_pub = self.create_publisher(PuckDetection, '/vision/puck_detection', qos)
        self.image_pub = (self.create_publisher(Image, '/vision/overhead/image_raw', qos)
                          if p['camera.publish_images'] else None)
        # RViz debugging; both cost nothing while nobody subscribes.
        # Reliable (depth 1): RViz Image displays default to Reliable, and a best-effort
        # publisher would leave them blank. Reliable also serves best-effort subscribers.
        self.debug_pub = self.create_publisher(
            Image, '/vision/debug_image', QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
        self.marker_pub = self.create_publisher(MarkerArray, '/vision/puck_marker', 10)

    def on_play_box(self, msg):
        """Take the box outline (play_box ns, id 1, table frame) from play_box_markers."""
        for m in msg.markers:
            if (m.ns == 'play_box' and m.id == 1 and m.type == Marker.LINE_STRIP and
                    m.header.frame_id == 'table' and len(m.points) >= 4):
                corners = [(p.x, p.y) for p in m.points]
                if corners[0] != corners[-1]:
                    corners.append(corners[0])
                # many points per edge: straight table lines curve with the lens distortion
                edge = [(ax + (bx - ax) * t / 20, ay + (by - ay) * t / 20, 0.0)
                        for (ax, ay), (bx, by) in zip(corners, corners[1:]) for t in range(20)]
                xs, ys = [c[0] for c in corners], [c[1] for c in corners]
                self.box_label = (f'play box x {min(xs):+.3f}..{max(xs):+.3f} '
                                  f'y {min(ys):+.3f}..{max(ys):+.3f}')
                self.box_pixels = self.calibration.project(edge)
                self.box_edge = edge
                return

    def publish_camera_tf(self):
        pose = self.calibration.pose
        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id, tf.child_frame_id = 'table', pose['child_frame']
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = \
            pose['translation']
        r = tf.transform.rotation
        r.x, r.y, r.z, r.w = pose['rotation_xyzw']
        self.tf_static.sendTransform(tf)

    def auto_calibration_loop(self):
        """Background thread: re-solve the webcam pose from the tags every period."""
        warned = 0.0
        moved_failures = 0
        previous_frame = None
        while rclpy.ok():
            time.sleep(self.auto_period)
            frame = self._latest_frame
            if frame is None or frame is previous_frame:
                continue
            previous_frame = frame
            new = self.auto.add_frame(frame)
            if new is None:
                moved = self.auto.visible_tags_displaced()
                moved_failures = moved_failures + 1 if moved else 0
                if moved_failures >= 2:
                    with self._pose_lock:
                        self._invalidate_pose = True
                        self._pending_pose = None
                if time.monotonic() - warned > 30:
                    warned = time.monotonic()
                    self.get_logger().warn(f'webcam auto calibration paused: {self.auto.last_error}')
                continue
            moved_failures = 0
            with self._pose_lock:
                self._pending_pose = new
                self._invalidate_pose = False

    def apply_pending_pose(self):
        with self._pose_lock:
            new, self._pending_pose = self._pending_pose, None
            invalidate, self._invalidate_pose = self._invalidate_pose, False
        if invalidate and self._pose_verified:
            self._pose_verified = False
            self.filter.reset()
            msg = calibration_message(self.calibration, self.get_clock().now().to_msg(),
                                      self.length, self.width)
            msg.valid = False
            self.calibration_pub.publish(msg)
            self.get_logger().warn('Visible table tags moved and the new pose failed validation. Waiting for a valid fit.')
        if new is None:
            return
        move, turn = pose_change(self.calibration, new)
        centers = np.asarray(new.pose['marker_centers_px'])
        previous = np.asarray(self.calibration.pose['marker_centers_px'])
        pixel_shift = np.linalg.norm(centers - previous, axis=1).max()
        if not self._pose_verified or pixel_shift > self.auto.jump_px:
            self.filter.reset()
            self.get_logger().info(
                f'Webcam pose verified with both tags ({new.pose["rms_reprojection_error_px"]:.2f} px '
                f'RMS, change {move * 1000:.0f} mm / {turn:.1f} deg)')
        self.calibration = new
        self._pose_verified = True
        if self.box_edge is not None:
            self.box_pixels = new.project(self.box_edge)
        self.publish_camera_tf()
        self.calibration_pub.publish(calibration_message(
            new, self.get_clock().now().to_msg(), self.length, self.width))

    def on_frame(self, bgr, stamp, read_wait_ns=0):
        processing_start = time.monotonic_ns()
        self._latest_frame = bgr
        if self.auto is not None:
            self.apply_pending_pose()
        frame_id = self.calibration.pose['child_frame']
        if self.get_parameter('tracking_enabled').value:
            self.track_frame(bgr, stamp, read_wait_ns, processing_start)
        else:
            if self.filter.last_stamp is not None:
                self.filter.reset()
            if self.debug_pub.get_subscription_count():
                preview = cv2.resize(bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                self.debug_pub.publish(to_msg(preview, stamp.to_msg(), frame_id))
        if self.image_pub is not None and self.image_pub.get_subscription_count():
            self.image_pub.publish(to_msg(bgr, stamp.to_msg(), frame_id))

    def track_frame(self, bgr, stamp, read_wait_ns, processing_start):
        calibration = self.calibration
        side_wall = self.width / 2 - self.radius
        debug = self.debug_pub.get_subscription_count() > 0
        rejected = [] if debug else None
        detections = []
        candidates = self.detector.candidates(bgr, rejected) if self._pose_verified else []
        for candidate in candidates:
            try:
                x, y, radius = calibration.measurements(candidate.u, candidate.v,
                                                          candidate.area_radius)
            except ValueError:
                if debug:
                    rejected.append((candidate.u, candidate.v, candidate.radius, 'no table hit'))
                continue
            size_ok = self.size_range[0] <= radius <= self.size_range[1]
            if (size_ok and
                    abs(x) <= self.length / 2 + 0.004 and abs(y) <= side_wall + 0.004):
                detections.append((candidate, (x, min(side_wall, max(-side_wall, y)))))
            elif debug:
                reason = f'size {200 * radius:.1f}cm' if not size_ok else 'off table'
                rejected.append((candidate.u, candidate.v, candidate.radius, reason))

        index = self.filter.update(stamp.nanoseconds * 1e-9, [d[1] for d in detections], side_wall)
        raw = PuckDetection()
        raw.header.stamp, raw.header.frame_id = stamp.to_msg(), 'table'
        if index is not None:
            hit, (raw.x, raw.y) = detections[index]
            raw.detected, raw.confidence = True, hit.confidence
            raw.u, raw.v, raw.radius_px = hit.u, hit.v, hit.radius
        self.raw_pub.publish(raw)

        state = PuckState()
        state.header = raw.header
        state.status = self.filter.status
        state.x, state.y, state.vx, state.vy = self.filter.state.tolist()
        state.covariance = self.filter.covariance.ravel().tolist()
        state.time_since_detection = self.filter.time_since_detection
        publish_ns = self.get_clock().now().nanoseconds
        self.state_pub.publish(state)
        if self.get_parameter('trace_timing').value:
            self.timing_pub.publish(String(data=json.dumps({
                'stage': 'vision', 'frame_ns': stamp.nanoseconds, 'publish_ns': publish_ns,
                'pose_verified': bool(self._pose_verified), 'color_candidates': len(candidates),
                'table_candidates': len(detections), 'detected': raw.detected,
                'read_wait_ns': read_wait_ns, 'processing_ns': time.monotonic_ns() - processing_start,
            })))
        if debug:
            self.publish_debug_image(bgr, stamp, detections, index, rejected, state)
        if self.marker_pub.get_subscription_count():
            self.publish_marker(state)

    STATUS_TEXT = {PuckState.STATUS_LOST: 'LOST', PuckState.STATUS_ACQUIRING: 'ACQUIRING',
                   PuckState.STATUS_TRACKING: 'TRACKING'}

    def publish_debug_image(self, bgr, stamp, detections, index, rejected, state):
        """Half-size webcam image: green = blob used, yellow = passed but not used,
        red = rejected (with the reason), plus the filtered state."""
        scale = 0.5
        img = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        if self.box_pixels is not None:
            pts = (self.box_pixels * scale).astype(np.int32).reshape(-1, 1, 2)
            overlay = img.copy()
            cv2.fillPoly(overlay, [pts], (60, 220, 60))
            cv2.addWeighted(overlay, 0.18, img, 0.82, 0, img)
            cv2.polylines(img, [pts], True, (60, 255, 60), 2, cv2.LINE_AA)
            top = pts[:, 0, :][np.argmin(pts[:, 0, 1])]
            cv2.putText(img, self.box_label, (int(top[0]) - 120, int(top[1]) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 255, 60), 1, cv2.LINE_AA)

        def circle(u, v, r, colour, label=None):
            c = (int(u * scale), int(v * scale))
            cv2.circle(img, c, max(2, int(r * scale)), colour, 2)
            if label:
                cv2.putText(img, label, (c[0] + int(r * scale) + 4, c[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)

        for u, v, r, reason in rejected:
            circle(u, v, r, (0, 0, 255), reason)
        for i, (hit, _) in enumerate(detections):
            circle(hit.u, hit.v, hit.radius, (0, 255, 0) if i == index else (0, 255, 255),
                   f'{hit.confidence:.2f}')
        text = (f'{self.STATUS_TEXT.get(state.status, state.status)}  '
                f'x {state.x:+.3f} y {state.y:+.3f} m  vx {state.vx:+.2f} vy {state.vy:+.2f} m/s'
                f'  unseen {state.time_since_detection:.2f}s')
        if not self._pose_verified:
            text = 'Waiting for both table tags to verify camera pose'
        cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(img, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 0) if state.status == PuckState.STATUS_TRACKING else (0, 165, 255),
                    1, cv2.LINE_AA)
        self.debug_pub.publish(to_msg(img, stamp.to_msg(), self.calibration.pose['child_frame']))

    def publish_marker(self, state):
        """The filtered puck in the table frame (green = tracking, orange = acquiring,
        grey = lost) and its velocity as an arrow (length = 0.25 s of travel)."""
        z = float(self.calibration.pose.get('puck_plane_z', 0.0))
        colour = {PuckState.STATUS_TRACKING: (0.1, 0.9, 0.1),
                  PuckState.STATUS_ACQUIRING: (1.0, 0.6, 0.0)}.get(state.status, (0.5, 0.5, 0.5))
        puck = Marker()
        puck.header = state.header
        puck.ns, puck.id, puck.type, puck.action = 'puck', 0, Marker.CYLINDER, Marker.ADD
        puck.pose.position.x, puck.pose.position.y, puck.pose.position.z = state.x, state.y, z / 2
        puck.pose.orientation.w = 1.0
        puck.scale.x = puck.scale.y = 2 * self.radius
        puck.scale.z = max(z, 0.002)
        puck.color.r, puck.color.g, puck.color.b = colour
        puck.color.a = 1.0
        arrow = Marker()
        arrow.header = state.header
        arrow.ns, arrow.id, arrow.type = 'puck', 1, Marker.ARROW
        arrow.action = Marker.ADD if state.status != PuckState.STATUS_LOST else Marker.DELETE
        arrow.pose.orientation.w = 1.0
        arrow.points = [Point(x=state.x, y=state.y, z=z),
                        Point(x=state.x + 0.25 * state.vx, y=state.y + 0.25 * state.vy, z=z)]
        arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.006, 0.012, 0.015
        arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = 0.1, 0.4, 1.0, 1.0
        self.marker_pub.publish(MarkerArray(markers=[puck, arrow]))

    def run(self):
        capture = open_camera(*self.camera)
        try:
            if self.controls:
                applied = set_controls(self.camera[0], self.controls)
                self.get_logger().info(f'Webcam settings: {applied}')
                failed = [k for k, v in applied.items() if isinstance(v, str)]
                if failed:
                    self.get_logger().warn(f'webcam did not accept {failed}: puck colour may drift')
            self.get_logger().info(f'Overhead tracking at {self.calibration.size} from the USB webcam')
            while rclpy.ok():
                waiting = time.monotonic_ns()
                ok, frame = capture.read()
                read_wait_ns = time.monotonic_ns() - waiting
                # OpenCV does not expose the webcam's capture timestamp here. Take the
                # receipt time immediately after reading the newest buffered frame.
                stamp = self.get_clock().now()
                if not ok or frame is None:
                    lost = PuckState()
                    lost.header.frame_id, lost.header.stamp = 'table', stamp.to_msg()
                    self.state_pub.publish(lost)
                    raise RuntimeError('the overhead USB webcam stopped delivering frames')
                if frame.shape[:2][::-1] != self.calibration.size:
                    raise RuntimeError('the camera delivered a different size than its intrinsics')
                self.on_frame(frame, stamp, read_wait_ns)
                rclpy.spin_once(self, timeout_sec=0.0)
        finally:
            capture.release()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = PuckTracker()
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
