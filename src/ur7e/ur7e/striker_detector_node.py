"""NODE: wrist RealSense point cloud -> /striker/detection (blue square on the striker cube).

Subscribes:  /camera/camera/depth/color/points   (sensor_msgs/PointCloud2, colored)
Publishes:   /striker/detection        airhockey_msgs/StrikerDetection (only when found)
             /crease/detection         airhockey_msgs/CreaseDetection: red semicircle front point
             /crease/points, /crease/markers   (cyan ball = place point)                [RViz]
             /crease/red_points        every red point in view, even if rejected        [RViz]
             /striker/blue_points      every blue point (incl. the table's blue parts)  [RViz]
             /striker/square_points    the accepted blob                               [RViz]
             /striker/markers          green box = striker, red = rejected blue blobs  [RViz]

All the logic is in striker_detector.py; this file only converts messages.
Parameters live under ``striker.*`` in config/ur7e.yaml and can be changed live:
    ros2 param set /striker_detector striker.height_tol 0.02
"""

from dataclasses import fields

import os

import numpy as np
import rclpy
import sensor_msgs_py.point_cloud2 as pc2
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from tf2_ros import Buffer, ExtrapolationException, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from airhockey_msgs.msg import CreaseDetection, StrikerDetection
from ur7e import constants as C
from ur7e import play_box
from ur7e.crease_detector import CreaseParams, detect_crease

# Robot's half of the table, TABLE frame, with margin past the end wall and the sides:
# where the robot-end semicircle must be (the far-end one is at x > 0).
ROBOT_HALF = play_box.PlayBox(-0.50, 0.0, -0.30, 0.30)
from ur7e.striker_detector import (DetectorParams, detect_striker, rgb_to_hsv_opencv,
                                   unpack_realsense_rgb)


def quat_to_matrix(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class StrikerDetectorNode(Node):
    def __init__(self):
        super().__init__('striker_detector')
        self.base_frame = self.declare_parameter('base_frame', C.BASE_FRAME).value
        topic = self.declare_parameter('striker.cloud_topic', C.WRIST_CLOUD_TOPIC).value
        # Camera frames are often stamped a little NEWER than the latest arm TF. Up to
        # this much (s), use the latest TF instead of dropping the frame. Exact while
        # the arm is still, which is the only time pick_striker uses detections.
        self.max_tf_lag = float(self.declare_parameter('striker.max_tf_lag', 0.15).value)
        for f in fields(DetectorParams):
            self.declare_parameter('striker.' + f.name, f.default)
        for f in fields(CreaseParams):
            self.declare_parameter('crease.' + f.name, f.default)
        # Only accept the semicircle at the ROBOT's end: its front point must be in the robot's
        # half of the table (table frame x < 0), placed in base_link with the registration.
        # Deliberately NOT the (tighter) play box: the place point may sit a few mm past it.
        self.crease_region = None
        for k in ('x_min', 'x_max', 'y_min', 'y_max', 'goal_corner_cut'):
            self.declare_parameter(f'play_box.{k}', 0.0)
        self.registration = self.declare_parameter('table_registration', '').value
        self.box = play_box.from_params(lambda n: self.get_parameter(n).value)
        self.registration_mtime = None
        if self.box is not None and self.registration:
            self.reload_region()
            self.get_logger().info('Semicircle must be in the robot half of the table')
        else:
            self.get_logger().warn('No play box / table_registration: the semicircle at EITHER end '
                                   'of the table can be chosen (pass table_registration:=...)')

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(PointCloud2, topic, self.on_cloud, 1)
        self.det_pub = self.create_publisher(StrikerDetection, '/striker/detection', 1)
        self.blue_pub = self.create_publisher(PointCloud2, '/striker/blue_points', 1)
        self.square_pub = self.create_publisher(PointCloud2, '/striker/square_points', 1)
        self.marker_pub = self.create_publisher(MarkerArray, '/striker/markers', 1)
        self.crease_pub = self.create_publisher(CreaseDetection, '/crease/detection', 1)
        self.crease_pts_pub = self.create_publisher(PointCloud2, '/crease/points', 1)
        self.red_pts_pub = self.create_publisher(PointCloud2, '/crease/red_points', 1)
        self.crease_marker_pub = self.create_publisher(MarkerArray, '/crease/markers', 1)
        self.get_logger().info(f'Looking for the striker square in {topic}')

    def reload_region(self):
        """Play box in base_link from the registration; redone when pick_striker
        re-measures the table (the file changes)."""
        try:
            mtime = os.path.getmtime(self.registration)
            if mtime == self.registration_mtime:
                return
            t, q = play_box.load_registration(self.registration)
        except (OSError, ValueError, KeyError, TypeError) as error:
            if self.registration_mtime is None:
                raise
            self.get_logger().error(f'keeping the old table registration: {error}',
                                    throttle_duration_sec=5.0)
            return
        self.crease_region = play_box.box_in_base(ROBOT_HALF, t, q)
        if self.registration_mtime is not None:
            self.get_logger().info('Table registration changed: robot half updated')
        self.registration_mtime = mtime

    def crease_params(self) -> CreaseParams:
        return CreaseParams(**{f.name: type(f.default)(self.get_parameter('crease.' + f.name).value)
                               for f in fields(CreaseParams)})

    def params(self) -> DetectorParams:
        return DetectorParams(**{f.name: type(f.default)(self.get_parameter('striker.' + f.name).value)
                                 for f in fields(DetectorParams)})

    def lookup_tf(self, msg: PointCloud2):
        stamp = Time.from_msg(msg.header.stamp)
        try:
            return self.tf_buffer.lookup_transform(self.base_frame, msg.header.frame_id, stamp,
                                                   timeout=Duration(seconds=0.02))
        except ExtrapolationException:
            pass                          # cloud newer than the newest arm TF: try the latest
        except TransformException as ex:
            self.get_logger().warn(f'No TF {msg.header.frame_id} -> {self.base_frame}: {ex}',
                                   throttle_duration_sec=2.0)
            return None
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, msg.header.frame_id, Time())
        except TransformException as ex:
            self.get_logger().warn(f'No TF {msg.header.frame_id} -> {self.base_frame}: {ex}',
                                   throttle_duration_sec=2.0)
            return None
        lag = (stamp - Time.from_msg(tf.header.stamp)).nanoseconds * 1e-9
        if lag > self.max_tf_lag:
            self.get_logger().warn(f'Arm TF is {lag * 1000:.0f} ms older than the camera frame '
                                   f'(> striker.max_tf_lag {self.max_tf_lag * 1000:.0f} ms), '
                                   'skipping frame', throttle_duration_sec=2.0)
            return None
        return tf

    def on_cloud(self, msg: PointCloud2):
        tf = self.lookup_tf(msg)
        if tf is None:
            return
        if 'rgb' not in [f.name for f in msg.fields]:
            self.get_logger().error('Point cloud has no rgb field (pointcloud.enable needs color)',
                                    throttle_duration_sec=5.0)
            return

        raw = pc2.read_points(msg, field_names=('x', 'y', 'z', 'rgb'), skip_nans=False)
        xyz = np.column_stack((raw['x'], raw['y'], raw['z'])).astype(np.float64)
        valid = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0)
        xyz = xyz[valid]
        hsv = rgb_to_hsv_opencv(unpack_realsense_rgb(raw['rgb'][valid]))

        t = tf.transform.translation
        rot = quat_to_matrix(tf.transform.rotation)
        pts = xyz @ rot.T + np.array([t.x, t.y, t.z])

        res = detect_striker(pts, hsv, self.params())

        header = msg.header
        header.frame_id = self.base_frame
        if len(res.blue_indices):
            self.blue_pub.publish(pc2.create_cloud_xyz32(header, pts[res.blue_indices].tolist()))
        self.publish_markers(header, res)
        self.find_crease(pts, hsv, header)

        if not res.ok:
            self.get_logger().info(f'No striker: {res.reason}', throttle_duration_sec=2.0)
            return
        s = res.striker
        self.square_pub.publish(pc2.create_cloud_xyz32(header, pts[s.indices].tolist()))
        out = StrikerDetection(header=header, x=s.x, y=s.y, top_z=s.top_z, yaw=s.yaw,
                               table_z=res.table_z, side_a=s.side_a, side_b=s.side_b,
                               num_points=s.num_points, num_blue_blobs=len(res.blobs))
        self.det_pub.publish(out)
        self.get_logger().info(
            f'Striker at ({s.x:.3f}, {s.y:.3f}) top {s.top_z:.3f} '
            f'({(s.top_z - res.table_z) * 100:.1f} cm above the surface it stands on), yaw {np.degrees(s.yaw):.0f} deg, '
            f'{s.side_a * 100:.1f} x {s.side_b * 100:.1f} cm, {len(res.blobs)} blue blob(s)',
            throttle_duration_sec=1.0)

    def find_crease(self, pts, hsv, header):
        if self.crease_region is not None:
            self.reload_region()
        cr = detect_crease(pts, hsv, self.crease_params(), region=self.crease_region)
        # every red point, accepted or not: shows what the camera sees when no crease is found
        self.red_pts_pub.publish(pc2.create_cloud_xyz32(header, pts[cr.red_indices].tolist()))
        arr = MarkerArray()
        arr.markers.append(Marker(header=header, ns='crease', action=Marker.DELETEALL))
        if not cr.ok:
            self.crease_marker_pub.publish(arr)
            self.get_logger().info(f'No crease: {cr.reason}', throttle_duration_sec=2.0)
            return
        self.crease_pts_pub.publish(pc2.create_cloud_xyz32(header, pts[cr.indices].tolist()))
        self.crease_pub.publish(CreaseDetection(
            header=header, front_x=cr.front_x, front_y=cr.front_y, center_x=cr.cx,
            center_y=cr.cy, radius=cr.radius, dir_x=cr.dir_x, dir_y=cr.dir_y,
            surface_z=cr.surface_z, span_deg=cr.span_deg, num_points=cr.num_points))
        ring = Marker(header=header, ns='crease', id=1, type=Marker.CYLINDER, action=Marker.ADD)
        ring.pose.position.x, ring.pose.position.y, ring.pose.position.z = cr.cx, cr.cy, cr.surface_z
        ring.pose.orientation.w = 1.0
        ring.scale.x = ring.scale.y = 2 * cr.radius
        ring.scale.z = 0.002
        ring.color.r, ring.color.a = 1.0, 0.3
        front = Marker(header=header, ns='crease', id=2, type=Marker.SPHERE, action=Marker.ADD)
        front.pose.position.x, front.pose.position.y = cr.front_x, cr.front_y
        front.pose.position.z = cr.surface_z
        front.pose.orientation.w = 1.0
        front.scale.x = front.scale.y = front.scale.z = 0.015
        front.color.g = front.color.b = front.color.a = 1.0
        arr.markers += [ring, front]
        self.crease_marker_pub.publish(arr)
        self.get_logger().info(
            f'Crease front point ({cr.front_x:.3f}, {cr.front_y:.3f}), r {cr.radius * 100:.1f} cm, '
            f'arc {cr.span_deg:.0f} deg, surface z {cr.surface_z:.3f}', throttle_duration_sec=1.0)

    def publish_markers(self, header, res):
        arr = MarkerArray()
        clear = Marker(header=header, action=Marker.DELETEALL)
        arr.markers.append(clear)
        for i, bl in enumerate(res.blobs):
            m = Marker(header=header, ns='striker', id=i + 1, type=Marker.CUBE, action=Marker.ADD)
            m.pose.position.x, m.pose.position.y, m.pose.position.z = bl.x, bl.y, bl.top_z
            m.pose.orientation.z, m.pose.orientation.w = np.sin(bl.yaw / 2), np.cos(bl.yaw / 2)
            m.scale.x, m.scale.y, m.scale.z = max(bl.side_a, 0.005), max(bl.side_b, 0.005), 0.004
            m.color.a = 0.8
            if bl.accepted and res.ok:
                m.color.g = 1.0
            else:
                m.color.r = 1.0
            arr.markers.append(m)
        self.marker_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = StrikerDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
