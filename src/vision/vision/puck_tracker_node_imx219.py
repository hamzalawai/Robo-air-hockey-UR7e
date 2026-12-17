"""LAB PC: receive the Jetson's IMX219 puck track over USB and publish it like puck_tracker_node.

The PC half of the IMX219 pipeline (the Jetson half is jetson_tracker_imx219.py). A drop-in
for puck_tracker_node.py + calibration_node.py: same node name (``puck_tracker_node``),
topics, message contents, frames and QoS, so prediction, the tools and the bags see no
difference, except that frames now come at 60 fps.

    ros2 launch airhockey_bringup vision_imx219.launch.py
    python3 -m vision.puck_tracker_node_imx219 --ros-args -p link.jetson_host:=192.168.55.1

Publishes:
    /vision/puck_state          PuckState      every frame (BEST_EFFORT, depth 1)
    /vision/puck_detection      PuckDetection  every frame
    /vision/debug_image         Image          only while subscribed (drawn on the Jetson)
    /vision/puck_marker         MarkerArray    only while subscribed
    /vision/overhead/image_raw  Image          camera.publish_images and subscribed (JPEG from the Jetson)
    /vision/table_calibration   TableCalibration  latched, on every camera pose change
    /tf_static                  table -> overhead_camera, on every camera pose change
    /vision/imx219/status       std_msgs/String   Jetson fps, processing time, temperature (JSON, 1 Hz)
    /airhockey/timing           std_msgs/String   when trace_timing is true (tools/measure_latency.py)

Stamps: the Jetson's frame delivery time converted to this PC's clock (link_imx219.ClockSync),
the same meaning as the webcam tracker's stamps. The camera's own pipeline delay before
delivery is not included; put the measured value in prediction.yaml ``extra_latency``.
"""

import json
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from geometry_msgs.msg import Point, TransformStamped
from sensor_msgs.msg import Image
from std_msgs.msg import String
from tf2_ros import StaticTransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from airhockey_msgs.msg import PuckDetection, PuckState, TableCalibration

from vision import link_imx219 as link


class PuckTrackerImx219(Node):
    def __init__(self):
        super().__init__('puck_tracker_node')
        defaults = {
            'link.jetson_host': link.JETSON_USB_IP, 'link.jetson_port': link.JETSON_PORT,
            'link.listen_port': link.PC_PORT, 'link.timeout': 0.5,
            'debug_fps': 15.0, 'debug_scale': 0.5,
            'camera.publish_images': False, 'image_fps': 30.0,
            'table_length': 0.0, 'table_width': 0.0, 'puck_radius': 0.0,
        }
        p = {name: self.declare_parameter(name, value).value for name, value in defaults.items()}
        self.p = p
        self.declare_parameter('trace_timing', False)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.state_pub = self.create_publisher(PuckState, '/vision/puck_state', qos)
        self.raw_pub = self.create_publisher(PuckDetection, '/vision/puck_detection', qos)
        self.debug_pub = self.create_publisher(Image, '/vision/debug_image', qos)
        self.image_pub = (self.create_publisher(Image, '/vision/overhead/image_raw', qos)
                          if p['camera.publish_images'] else None)
        self.marker_pub = self.create_publisher(MarkerArray, '/vision/puck_marker', 10)
        self.timing_pub = self.create_publisher(String, '/airhockey/timing', 20)
        self.status_pub = self.create_publisher(String, '/vision/imx219/status', 10)
        self.calibration_pub = self.create_publisher(
            TableCalibration, '/vision/table_calibration',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.tf_static = StaticTransformBroadcaster(self)
        self.pose = None
        self.link_up = False
        self.last_status_log = 0.0

        self.link = link.PcLink(p['link.jetson_host'], p['link.jetson_port'], p['link.listen_port'],
                                on_state=self.on_state, on_pose=self.on_pose,
                                on_status=self.on_status, on_image=self.on_image)
        self.update_requests()
        self.create_timer(0.1, self.watchdog)
        self.link.start()
        self.get_logger().info(
            f'Waiting for the Jetson tracker at {p["link.jetson_host"]}:{p["link.jetson_port"]} '
            f'(listening on UDP {p["link.listen_port"]})')

    # -- callbacks from the link's receive thread ---------------------------------------

    def on_state(self, msg: link.StateMsg, stamp_ns, recv_ns):
        raw = PuckDetection()
        raw.header.stamp, raw.header.frame_id = Time(nanoseconds=stamp_ns).to_msg(), 'table'
        if msg.detected:
            raw.detected, raw.confidence = True, msg.confidence
            raw.u, raw.v, raw.radius_px = msg.u, msg.v, msg.radius_px
            raw.x, raw.y = msg.det_x, msg.det_y
        self.raw_pub.publish(raw)

        state = PuckState()
        state.header = raw.header
        state.status = msg.status
        state.x, state.y, state.vx, state.vy = msg.x, msg.y, msg.vx, msg.vy
        state.covariance = [float(c) for c in msg.covariance]
        state.time_since_detection = msg.time_since_detection
        publish_ns = self.get_clock().now().nanoseconds
        self.state_pub.publish(state)
        if self.get_parameter('trace_timing').value:
            self.timing_pub.publish(String(data=json.dumps({
                'stage': 'vision', 'frame_ns': stamp_ns, 'publish_ns': publish_ns,
                'read_wait_ns': msg.read_wait_ns,
                'processing_ns': publish_ns - stamp_ns,           # delivery on the Jetson -> here
                'jetson_processing_ns': msg.processing_ns, 'receive_ns': recv_ns,
            })))
        if self.marker_pub.get_subscription_count():
            self.publish_marker(state)

    def on_pose(self, pose):
        if self.pose is not None and pose.get('version') == self.pose.get('version'):
            return
        first = self.pose is None
        self.pose = pose
        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id, tf.child_frame_id = 'table', pose['child_frame']
        t, q = tf.transform.translation, tf.transform.rotation
        t.x, t.y, t.z = pose['translation']
        q.x, q.y, q.z, q.w = pose['rotation_xyzw']
        self.tf_static.sendTransform(tf)

        msg = TableCalibration()
        msg.header.frame_id, msg.header.stamp = pose['child_frame'], tf.header.stamp
        msg.valid = True
        msg.homography = [float(v) for v in pose['homography']]
        msg.table_length = float(self.p['table_length'] or pose.get('table_length', 0.0))
        msg.table_width = float(self.p['table_width'] or pose.get('table_width', 0.0))
        ids = [int(i) for i in pose.get('marker_ids', [])][:4]
        msg.marker_ids = ids + [-1] * (4 - len(ids))
        centers = [float(v) for c in pose.get('marker_centers_px', [])[:4] for v in c]
        msg.marker_centers_px = centers + [0.0] * (8 - len(centers))
        msg.reprojection_error = float(pose['rms_reprojection_error_px'])
        self.calibration_pub.publish(msg)
        if first:
            self.get_logger().info(
                f'Jetson camera pose received ({msg.reprojection_error:.2f} px tag fit), '
                f'image {pose.get("image_size")}')
            mismatch = [k for k in ('table_length', 'table_width', 'puck_radius')
                        if self.p[k] and abs(self.p[k] - pose.get(k, self.p[k])) > 0.001]
            if mismatch:
                self.get_logger().warn(
                    'The Jetson uses different ' + ', '.join(
                        f'{k} ({pose[k]} vs {self.p[k]} here)' for k in mismatch) +
                    ': give it the same table YAML (--table-config) as this PC.')

    def on_status(self, status):
        self.status_pub.publish(String(data=json.dumps(status)))
        now = time.monotonic()
        if now - self.last_status_log >= 30.0:
            self.last_status_log = now
            sync = self.link.clock
            self.get_logger().info(
                f'Jetson: {status.get("fps")} fps, {status.get("processing_ms")} ms/frame, '
                f'{status.get("temp_c")} C, {self.link.dropped} datagrams lost; clock sync '
                + (f'{sync.rtt_ns / 1e3:.0f} us round trip' if sync.synced else 'not yet'))

    def on_image(self, purpose, stamp_ns, jpeg):
        pub = self.debug_pub if purpose == link.IMAGE_DEBUG else self.image_pub
        if pub is None or not pub.get_subscription_count():
            return
        import cv2
        import numpy as np
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            return
        msg = Image()
        msg.header.stamp = Time(nanoseconds=stamp_ns).to_msg()
        msg.header.frame_id = self.pose['child_frame'] if self.pose else 'overhead_camera'
        msg.height, msg.width = bgr.shape[:2]
        msg.encoding, msg.step = 'bgr8', msg.width * 3
        msg.data.frombytes(bgr.tobytes())    # `msg.data = bytes` is ~100x slower
        pub.publish(msg)

    # -- timer ------------------------------------------------------------------------

    def update_requests(self):
        """Ask the Jetson for images only while somebody subscribes."""
        p = self.p
        debug = p['debug_fps'] if self.debug_pub.get_subscription_count() else 0.0
        raw = (p['image_fps'] if self.image_pub is not None and
               self.image_pub.get_subscription_count() else 0.0)
        self.link.set_requests(debug_fps=float(debug), debug_scale=float(p['debug_scale']),
                               image_fps=float(raw))

    def watchdog(self):
        self.update_requests()
        last = self.link.last_state_ns
        alive = last is not None and time.time_ns() - last < self.p['link.timeout'] * 1e9
        if alive and not self.link_up:
            self.get_logger().info('Receiving the puck track from the Jetson')
        elif not alive and self.link_up:
            lost = PuckState()
            lost.header.frame_id = 'table'
            lost.header.stamp = self.get_clock().now().to_msg()
            self.state_pub.publish(lost)
            self.get_logger().warn('No data from the Jetson tracker: is it running, and is the '
                                   'USB cable in? (published a LOST puck state)')
        self.link_up = alive

    def publish_marker(self, state):
        """As puck_tracker_node: the filtered puck (green tracking, orange acquiring, grey
        lost) and its velocity as an arrow (length = 0.25 s of travel)."""
        z = float(self.pose.get('puck_plane_z', 0.0)) if self.pose else 0.0
        radius = self.p['puck_radius'] or (self.pose or {}).get('puck_radius', 0.02)
        colour = {PuckState.STATUS_TRACKING: (0.1, 0.9, 0.1),
                  PuckState.STATUS_ACQUIRING: (1.0, 0.6, 0.0)}.get(state.status, (0.5, 0.5, 0.5))
        puck = Marker()
        puck.header = state.header
        puck.ns, puck.id, puck.type, puck.action = 'puck', 0, Marker.CYLINDER, Marker.ADD
        puck.pose.position.x, puck.pose.position.y, puck.pose.position.z = state.x, state.y, z / 2
        puck.pose.orientation.w = 1.0
        puck.scale.x = puck.scale.y = 2 * radius
        puck.scale.z = max(z, 0.002)
        puck.color.r, puck.color.g, puck.color.b = colour
        puck.color.a = 1.0
        arrow = Marker()
        arrow.header = state.header
        arrow.ns, arrow.id, arrow.type = 'puck', 1, Marker.ARROW
        arrow.action = Marker.ADD if state.status != PuckState.STATUS_LOST else Marker.DELETE
        arrow.pose.orientation.w = 1.0
        if all(map(math.isfinite, (state.x, state.y, state.vx, state.vy))):
            arrow.points = [Point(x=state.x, y=state.y, z=z),
                            Point(x=state.x + 0.25 * state.vx, y=state.y + 0.25 * state.vy, z=z)]
        arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.006, 0.012, 0.015
        arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = 0.1, 0.4, 1.0, 1.0
        self.marker_pub.publish(MarkerArray(markers=[puck, arrow]))

    def destroy_node(self):
        self.link.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = PuckTrackerImx219()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
