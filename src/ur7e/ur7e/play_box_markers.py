"""Show the play safety box (striker CENTER limits, TABLE frame) in RViz.

    ros2 run ur7e play_box_markers --ros-args --params-file install/ur7e/share/ur7e/config/ur7e.yaml

Publishes /ur7e/play_box_markers (MarkerArray, transient local, so RViz gets it whenever
it subscribes) in the ``table`` frame:
    green fill + outline  where the striker CENTER may go (play_box in ur7e.yaml)
    faint ring            the striker's footprint at each corner (its edge reaches there)
    cyan sphere           the saved place point (red semicircle tip), if a recent
                          pick_striker --place saved one (base_link)
Started by arm.launch.py; run it on its own to check the box without the arm. With
``-p table_registration:=$PWD/table_to_base_live.yaml`` it also publishes the measured
base_link -> table TF (arm.launch.py does that itself), so RViz can draw the box over the
wrist RealSense image (Camera display) and in base_link.
"""

from collections import deque
import math
import os
from statistics import median

import rclpy
from geometry_msgs.msg import Point, PointStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from geometry_msgs.msg import TransformStamped
from tf2_ros import StaticTransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray
from airhockey_msgs.msg import CreaseDetection

from ur7e import grip_store
from ur7e import play_box as pb


def _marker(frame, mid, kind, rgba):
    m = Marker(ns='play_box', id=mid, type=kind, action=Marker.ADD)
    m.header.frame_id = frame
    m.pose.orientation.w = 1.0
    m.color.r, m.color.g, m.color.b, m.color.a = rgba
    return m


class PlayBoxMarkers(Node):
    def __init__(self):
        super().__init__('play_box_markers')
        for name in ('x_min', 'x_max', 'y_min', 'y_max', 'goal_corner_cut'):
            self.declare_parameter(f'play_box.{name}', 0.0)
        self.declare_parameter('boundary.striker_radius', 0.0275)
        self.declare_parameter('play_height_file', grip_store.DEFAULT_PATH)
        self.declare_parameter('play_height_max_age_h', 6.0)
        self.declare_parameter('paddle_length', 0.15)
        self.declare_parameter('table_registration', '')
        self.box = pb.from_params(lambda n: self.get_parameter(n).value)
        if self.box is None:
            raise ValueError('play_box is not set (pass ur7e.yaml with --params-file)')
        self.registration = self.get_parameter('table_registration').value
        self.registration_mtime = None
        self.table_pose = None
        self.crease_samples = deque(maxlen=5)
        self.live_center = None
        if self.registration:
            self.tf_static = StaticTransformBroadcaster(self)
            self.reload_registration()
            # pick_striker re-measures the table at every start: follow the file.
            self.create_timer(1.0, self.reload_registration)
            self.create_subscription(CreaseDetection, '/crease/detection', self.on_crease, 1)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(MarkerArray, '/ur7e/play_box_markers', qos)
        self.crease_pub = self.create_publisher(PointStamped, '/vision/crease_center_table', qos)
        b = self.box
        self.get_logger().info(f'Play box (table frame): x {b.x_min:+.3f}..{b.x_max:+.3f}, '
                               f'y {b.y_min:+.3f}..{b.y_max:+.3f} m')
        self.publish()
        self.create_timer(2.0, self.publish)   # also picks up a newly saved place point

    def reload_registration(self):
        """(Re)publish base_link -> table whenever the registration file changes."""
        try:
            mtime = os.path.getmtime(self.registration)
        except OSError:
            if self.registration_mtime is None:
                raise
            return
        if mtime == self.registration_mtime:
            return
        try:
            t, q = pb.load_registration(self.registration)
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.get_logger().error(f'ignoring {self.registration}: {error}')
            return
        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id, tf.child_frame_id = 'base_link', 'table'
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = t
        r = tf.transform.rotation
        r.x, r.y, r.z, r.w = q
        self.tf_static.sendTransform(tf)
        self.get_logger().info(
            f'{"Reloaded" if self.registration_mtime else "Publishing"} base_link -> table from '
            f'{self.registration}: table center ({t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f})')
        self.registration_mtime = mtime
        self.table_pose = t, q
        self.crease_samples.clear()
        self.live_center = None

    def on_crease(self, msg):
        """Keep a stable wrist observation for rounds with an older pickup record."""
        if (self.table_pose is None or self.live_center is not None or
                msg.header.frame_id != 'base_link' or msg.num_points == 0):
            return
        center = pb.base_to_table((msg.center_x, msg.center_y, msg.surface_z), *self.table_pose)
        if not (all(map(math.isfinite, center)) and self.box.x_min-msg.radius <= center[0] < self.box.x_min+.05
                and self.box.y_min <= center[1] <= self.box.y_max):
            return
        self.crease_samples.append(center)
        if len(self.crease_samples) < self.crease_samples.maxlen:
            return
        xyz = tuple(map(median, zip(*self.crease_samples)))
        if max(math.dist(point, xyz) for point in self.crease_samples) <= .008:
            self.live_center = PointStamped()
            self.live_center.header.frame_id = 'table'
            self.live_center.header.stamp = msg.header.stamp
            self.live_center.point.x, self.live_center.point.y, self.live_center.point.z = xyz
            self.publish()

    def publish(self):
        b, z = self.box, 0.002   # just above the playing surface (table frame z = 0)
        markers = []
        corners = b.corners()
        fill = _marker('table', 0, Marker.TRIANGLE_LIST, (0.1, 0.9, 0.2, 0.25))
        fill.scale.x = fill.scale.y = fill.scale.z = 1.
        fill.points = [Point(x=x, y=y, z=z/2) for i in range(1, len(corners)-1)
                       for x, y in (corners[0], corners[i], corners[i+1])]
        markers.append(fill)
        outline = _marker('table', 1, Marker.LINE_STRIP, (0.1, 1.0, 0.2, 1.0))
        outline.scale.x = 0.004
        outline.points = [Point(x=x, y=y, z=z) for x, y in corners + corners[:1]]
        markers.append(outline)
        radius = float(self.get_parameter('boundary.striker_radius').value)
        for i, (cx, cy) in enumerate(corners):
            ring = _marker('table', 10 + i, Marker.LINE_STRIP, (0.1, 1.0, 0.2, 0.5))
            ring.scale.x = 0.0015
            ring.points = [Point(x=cx + radius * math.cos(a), y=cy + radius * math.sin(a), z=z)
                           for a in (2 * math.pi * k / 32 for k in range(33))]
            markers.append(ring)
        label = _marker('table', 2, Marker.TEXT_VIEW_FACING, (1.0, 1.0, 1.0, 1.0))
        label.pose.position.x, label.pose.position.y = (b.x_min + b.x_max) / 2, b.y_max + 0.03
        label.pose.position.z = 0.03
        label.scale.z = 0.02
        label.text = (f'striker center box  x {b.x_min:+.3f}..{b.x_max:+.3f}  '
                      f'y {b.y_min:+.3f}..{b.y_max:+.3f} m (table)')
        markers.append(label)

        place = _marker('base_link', 3, Marker.SPHERE, (0.0, 0.9, 1.0, 1.0))
        measured = PointStamped()
        try:
            grip = grip_store.load(self.get_parameter('play_height_file').value,
                                   float(self.get_parameter('play_height_max_age_h').value),
                                   required=('place_x', 'place_y', 'play_wrist_z'))
            place.pose.position.x, place.pose.position.y = float(grip['place_x']), float(grip['place_y'])
            place.pose.position.z = (float(grip['play_wrist_z']) -
                                     float(self.get_parameter('paddle_length').value))
            place.scale.x = place.scale.y = place.scale.z = 0.015
            center = grip.get('crease_center_table')
            if isinstance(center, (tuple, list)) and len(center) == 3 and all(map(math.isfinite, center)):
                measured.header.frame_id = 'table'
                measured.header.stamp.sec = int(grip['saved_unix'])
                measured.point.x, measured.point.y, measured.point.z = center
        except (RuntimeError, ValueError, TypeError, KeyError, OSError):
            place.action = Marker.DELETE      # no recent placement saved
        # An empty frame withdraws a previous measurement after its placement expires.
        if not measured.header.frame_id and self.live_center is not None:
            measured = self.live_center
        self.crease_pub.publish(measured)
        markers.append(place)
        for m in markers:
            m.header.stamp = self.get_clock().now().to_msg()
        self.pub.publish(MarkerArray(markers=markers))


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = PlayBoxMarkers()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
