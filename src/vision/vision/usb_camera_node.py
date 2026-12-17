"""NODE: USB webcam (Tewiky 1080p/30) -> ROS images, for viewing and calibration.

    ros2 run vision usb_camera_node
    ros2 run vision usb_camera_node --ros-args -p device:=/dev/video0 -p preview_scale:=0.5

Only one program can use the webcam at a time: stop this before puck_tracker_node or
the calibration scripts (puck_tracker_node can publish its own frames with
camera.publish_images:=true).

Publishes:
    /usb_cam/image_raw      sensor_msgs/Image bgr8, full resolution (1920x1080)
    /usb_cam/image_preview  sensor_msgs/Image bgr8, scaled by preview_scale, for RViz /
                            rqt_image_view (a raw 1080p frame is ~6 MB, too big to view
                            smoothly). Not published when preview_scale is 1.0.

Opens the camera with vision.usb_camera (1080p MJPEG, same mode as the calibration).
Capture runs in its own thread and only the newest frame is published.
"""

import threading

import cv2
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image

from vision.usb_camera import FPS, HEIGHT, WIDTH, open_camera


def to_msg(frame, stamp, frame_id):
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height, msg.width = frame.shape[:2]
    msg.encoding = 'bgr8'
    msg.step = msg.width * 3
    msg.data.frombytes(frame.tobytes())   # ~4 ms at 1080p; `msg.data = bytes` takes ~330 ms
    return msg


class UsbCameraNode(Node):
    def __init__(self):
        super().__init__('usb_camera')
        p = {
            'device': 'auto', 'width': WIDTH, 'height': HEIGHT, 'fps': FPS,
            'frame_id': 'overhead_camera', 'preview_scale': 0.5,
        }
        for k, v in p.items():
            self.declare_parameter(k, v)
        p = {k: self.get_parameter(k).value for k in p}
        self.frame_id, self.scale = p['frame_id'], float(p['preview_scale'])

        self.cap = open_camera(p['device'], p['width'], p['height'], p['fps'])
        self.get_logger().info(f'{p["device"]}: {p["width"]}x{p["height"]} MJPG @ {p["fps"]} fps; '
                               f'preview x{self.scale:g} on /usb_cam/image_preview')

        self.raw_pub = self.create_publisher(Image, '/usb_cam/image_raw', 1)
        self.preview_pub = (self.create_publisher(Image, '/usb_cam/image_preview', 1)
                            if 0 < self.scale < 1 else None)
        self.running = True
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        fails = 0
        while self.running and rclpy.ok():
            ok, frame = self.cap.read()
            if not ok:
                fails += 1
                if fails % 30 == 1:
                    self.get_logger().warn('no frame from the camera')
                continue
            fails = 0
            try:
                stamp = self.get_clock().now().to_msg()
                if self.raw_pub.get_subscription_count():
                    self.raw_pub.publish(to_msg(frame, stamp, self.frame_id))
                if self.preview_pub is not None and self.preview_pub.get_subscription_count():
                    small = cv2.resize(frame, None, fx=self.scale, fy=self.scale,
                                       interpolation=cv2.INTER_AREA)
                    self.preview_pub.publish(to_msg(small, stamp, self.frame_id))
            except Exception:                    # shutting down (context gone)
                if self.running and rclpy.ok():
                    raise
                return

    def destroy_node(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = UsbCameraNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():                 # a real error, not Ctrl-C tearing the context down
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
