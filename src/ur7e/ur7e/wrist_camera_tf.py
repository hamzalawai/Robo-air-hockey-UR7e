"""Publish wrist_3_link -> camera_link for the wrist RealSense, with the tag correction.

    (started by pick.launch.py with its cam_* arguments)

The mounting (cam_x/y/z and cam_qx..qw = wrist_3_link -> camera_depth_optical_frame) was
measured by hand. On top of it comes a small rotation that table_to_base_aruco measures
from the two table tags at every start (the tags sit at the same height on the flat
table) and saves to ``correction_file``. This node republishes the transform whenever
that file changes, so the wrist camera, the table registration, the striker/semicircle
detectors and RViz all use the same corrected camera.
"""

import math
import os

import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from tf2_ros import StaticTransformBroadcaster
import yaml

# camera_link -> camera_depth_optical_frame on every RealSense D4xx: rpy(-90, 0, -90) deg.
LINK_TO_DEPTH_OPTICAL_XYZW = (-0.5, 0.5, -0.5, 0.5)
DEFAULT_CORRECTION = '~/.ros/airhockey/wrist_camera_correction.yaml'


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def normalized(q):
    n = math.sqrt(sum(v * v for v in q))
    return tuple(v / n for v in q)


def wrist_to_camera_link(q_wrist_optical):
    """wrist->camera_link rotation (xyzw) from the wrist->depth_optical rotation. Same
    origin: camera_link and the depth optical frame differ only by a rotation."""
    x, y, z, w = LINK_TO_DEPTH_OPTICAL_XYZW
    return quat_mul(normalized(q_wrist_optical), (-x, -y, -z, w))


def load_correction(path):
    """camera_link-frame correction quaternion (xyzw) from the file; identity if none."""
    path = os.path.expanduser(path)
    if not os.path.isfile(path):
        return (0.0, 0.0, 0.0, 1.0), None
    data = yaml.safe_load(open(path, encoding='utf-8')) or {}
    q = tuple(float(v) for v in data['rotation_xyzw_camera_link'])
    if len(q) != 4 or not math.isclose(math.sqrt(sum(v * v for v in q)), 1.0, abs_tol=1e-4):
        raise ValueError(f'{path}: invalid rotation')
    return q, data


class WristCameraTf(Node):
    def __init__(self):
        super().__init__('wrist_camera_tf')
        p = {k: float(self.declare_parameter('cam_' + k, d).value) for k, d in
             (('x', -0.025), ('y', 0.13), ('z', 0.0), ('qx', 0.0), ('qy', 0.0), ('qz', 0.0),
              ('qw', 1.0))}
        self.translation = (p['x'], p['y'], p['z'])
        self.base_rotation = wrist_to_camera_link((p['qx'], p['qy'], p['qz'], p['qw']))
        self.path = self.declare_parameter('correction_file', DEFAULT_CORRECTION).value
        self.broadcaster = StaticTransformBroadcaster(self)
        self.mtime = -1.0
        self.reload()
        self.create_timer(1.0, self.reload)

    def reload(self):
        path = os.path.expanduser(self.path)
        mtime = os.path.getmtime(path) if os.path.isfile(path) else 0.0
        if mtime == self.mtime:
            return
        try:
            correction, data = load_correction(path)
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
            self.get_logger().error(f'ignoring {path}: {error}')
            return
        self.mtime = mtime
        q = normalized(quat_mul(self.base_rotation, correction))
        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id, tf.child_frame_id = 'wrist_3_link', 'camera_link'
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = \
            self.translation
        r = tf.transform.rotation
        r.x, r.y, r.z, r.w = q
        self.broadcaster.sendTransform(tf)
        angle = math.degrees(2 * math.acos(min(1.0, abs(correction[3]))))
        self.get_logger().info(
            f'wrist_3_link -> camera_link published, tag correction {angle:.2f} deg'
            + (f' (measured {data.get("created", "?")})' if data else ' (none saved yet)'))


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = WristCameraTf()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
