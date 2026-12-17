"""Publish the saved overhead calibration and its static optical transform."""

import math

from geometry_msgs.msg import TransformStamped
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from tf2_ros import StaticTransformBroadcaster

from airhockey_msgs.msg import TableCalibration

from vision.homography import CameraCalibration


def calibration_message(calibration, stamp, length, width):
    metadata = calibration.pose
    msg = TableCalibration()
    msg.header.frame_id, msg.header.stamp = metadata['child_frame'], stamp
    msg.valid = True
    msg.homography = calibration.homography.ravel().tolist()
    msg.table_length, msg.table_width = length, width
    msg.marker_ids = [*metadata['marker_ids'], -1, -1]
    msg.marker_centers_px = [v for pair in metadata['marker_centers_px'] for v in pair] + [0.0] * 4
    msg.reprojection_error = metadata['rms_reprojection_error_px']
    return msg


class CalibrationNode(Node):
    def __init__(self):
        super().__init__('calibration_node')
        intrinsics = self.declare_parameter('intrinsics_path', '').value
        pose = self.declare_parameter('camera_pose_path', '').value
        max_error = self.declare_parameter('max_reprojection_error_px', 2.0).value
        # False while puck_tracker_node's auto calibration publishes the (updated) TF.
        publish_tf = self.declare_parameter('publish_tf', True).value
        length = self.declare_parameter('table_length', 0.0).value
        width = self.declare_parameter('table_width', 0.0).value
        if not all(math.isfinite(v) and v > 0 for v in (length, width, max_error)):
            raise ValueError('set measured table dimensions and a positive pose error limit')
        calibration = CameraCalibration.load(intrinsics, pose, max_error)
        metadata = calibration.pose
        camera_frame = metadata['child_frame']
        if not isinstance(camera_frame, str) or not camera_frame or camera_frame == 'table':
            raise ValueError('camera_pose.yaml needs a distinct optical frame')

        msg = calibration_message(calibration, self.get_clock().now().to_msg(), length, width)
        self.publisher = self.create_publisher(
            TableCalibration, '/vision/table_calibration',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.publisher.publish(msg)

        tf = TransformStamped()
        tf.header.stamp, tf.header.frame_id = msg.header.stamp, 'table'
        tf.child_frame_id = camera_frame
        t, q = tf.transform.translation, tf.transform.rotation
        t.x, t.y, t.z = metadata['translation']
        q.x, q.y, q.z, q.w = metadata['rotation_xyzw']
        if publish_tf:
            self.tf = StaticTransformBroadcaster(self)
            self.tf.sendTransform(tf)
        self.get_logger().info(f'Published overhead calibration ({msg.reprojection_error:.2f} px RMS)')


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = CalibrationNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
