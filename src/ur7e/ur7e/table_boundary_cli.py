"""CLI: measure where the striker may go on the robot's half of the table, once per startup.

    ros2 run ur7e table_boundary --ros-args --params-file install/ur7e/share/ur7e/config/ur7e.yaml

Needs pick.launch.py running (RealSense + wrist camera TF). Free drive the arm so
the wrist camera sees the robot's half of the air hockey table: the black walls
around it, the red crease, and the red/white center line. Then:

    Enter  take a snapshot here (hold the arm still). Do it from 1-3 poses so
           together they cover the whole half, walls included.
    d      done: compute, show in RViz, save to ~/.ros/airhockey/table_boundary.yaml
    q      quit without saving

RViz: add MarkerArray /table_boundary/markers (fixed frame base_link):
    white = robot half of the playing surface as seen, green = where the striker
    CENTER may go (walls and center line minus striker radius + clearance), red =
    center line. arm_controller_node loads the file and keeps showing it.
See table_boundary.py for the method.
"""

import sys
import threading
import time
from dataclasses import fields

import numpy as np
import rclpy
import sensor_msgs_py.point_cloud2 as pc2
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Header
from tf2_ros import Buffer, ExtrapolationException, TransformException, TransformListener
from visualization_msgs.msg import MarkerArray

from ur7e import constants as C
from ur7e import grip_store
from ur7e.boundary_markers import boundary_markers
from ur7e.crease_detector import CreaseParams, detect_crease
from ur7e.striker_detector import rgb_to_hsv_opencv, unpack_realsense_rgb
from ur7e.striker_detector_node import quat_to_matrix
from ur7e.table_boundary import BoundaryParams, compute_boundary, polygon_area, voxel_downsample

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class BoundaryTool(Node):
    def __init__(self):
        super().__init__('table_boundary')
        for f in fields(BoundaryParams):
            self.declare_parameter('boundary.' + f.name, f.default)
        for f in fields(CreaseParams):
            self.declare_parameter('crease.' + f.name, f.default)
        self.declare_parameter('boundary.file', grip_store.BOUNDARY_PATH)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self._lock = threading.Lock()
        self._want_after = None          # capture clouds stamped after this time
        self._captured = []
        self.create_subscription(PointCloud2, C.WRIST_CLOUD_TOPIC, self.on_cloud, 1)
        self.marker_pub = self.create_publisher(MarkerArray, '/table_boundary/markers', LATCHED)

    def params(self, prefix, cls):
        return cls(**{f.name: type(f.default)(self.get_parameter(prefix + f.name).value)
                      for f in fields(cls)})

    def on_cloud(self, msg):
        with self._lock:
            if self._want_after is None or Time.from_msg(msg.header.stamp) < self._want_after:
                return
        stamp = Time.from_msg(msg.header.stamp)
        try:
            tf = self.tf_buffer.lookup_transform(C.BASE_FRAME, msg.header.frame_id, stamp,
                                                 timeout=Duration(seconds=0.05))
        except ExtrapolationException:
            try:
                tf = self.tf_buffer.lookup_transform(C.BASE_FRAME, msg.header.frame_id, Time())
            except TransformException:
                return
        except TransformException:
            return
        raw = pc2.read_points(msg, field_names=('x', 'y', 'z', 'rgb'), skip_nans=False)
        xyz = np.column_stack((raw['x'], raw['y'], raw['z'])).astype(np.float64)
        valid = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0)
        xyz = xyz[valid]
        hsv = rgb_to_hsv_opencv(unpack_realsense_rgb(raw['rgb'][valid]))
        t = tf.transform.translation
        pts = xyz @ quat_to_matrix(tf.transform.rotation).T + np.array([t.x, t.y, t.z])
        pts, hsv = voxel_downsample(pts, hsv, 0.005)
        with self._lock:
            self._captured.append((pts, hsv))

    def snapshot(self, n_clouds=3, timeout=5.0):
        with self._lock:
            self._captured = []
            self._want_after = self.get_clock().now() + Duration(seconds=0.3)
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            with self._lock:
                if len(self._captured) >= n_clouds:
                    break
            time.sleep(0.05)
        with self._lock:
            self._want_after = None
            got = self._captured
        if not got:
            return None
        return np.vstack([p for p, _ in got]), np.vstack([h for _, h in got])


def main(args=None):
    rclpy.init(args=args)
    node = BoundaryTool()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    print(__doc__.split('Then:')[1].split('RViz:')[0])
    all_pts, all_hsv = [], []
    best_crease = None          # crease from the single snapshot that saw it best
    ok = False
    try:
        while True:
            cmd = input(f'[{len(all_pts)} snapshot(s)] Enter = snapshot, d = done, q = quit: '
                        ).strip().lower()
            if cmd.startswith('q'):
                break
            if cmd.startswith('d'):
                if not all_pts:
                    print('  take at least one snapshot first')
                    continue
                prm = node.params('boundary.', BoundaryParams)
                if best_crease is None:
                    print('  no snapshot saw the whole red crease (and a bit past the goal end).'
                          ' Take one that does.')
                    continue
                res = compute_boundary(np.vstack(all_pts), np.vstack(all_hsv), prm,
                                       node.params('crease.', CreaseParams), crease=best_crease)
                if not res.ok:
                    print(f'  FAILED: {res.reason}\n  Take more snapshots and press d again.')
                    continue
                xs, ys = [p[0] for p in res.safe], [p[1] for p in res.safe]
                print(f'  surface z {res.surface_z:.3f}; robot half seen: '
                      f'{polygon_area(res.hull) * 1e4:.0f} cm^2')
                print(f'  striker-center zone: {polygon_area(res.safe) * 1e4:.0f} cm^2, '
                      f'x {min(xs):.3f}..{max(xs):.3f}, y {min(ys):.3f}..{max(ys):.3f} (base_link)')
                data = {
                    'surface_z': res.surface_z,
                    'safe': [list(map(float, p)) for p in res.safe],
                    'hull': [list(map(float, p)) for p in res.hull],
                    'line_point': list(res.line_point), 'line_dir': list(res.line_dir),
                    'robot_normal': list(res.robot_normal),
                    'line_extent': [list(p) for p in res.line_extent],
                    'crease_front': list(res.crease_front),
                    'striker_radius': prm.striker_radius, 'clearance': prm.clearance,
                    'snapshots': len(all_pts),
                }
                header = Header(frame_id=C.BASE_FRAME, stamp=node.get_clock().now().to_msg())
                node.marker_pub.publish(boundary_markers(header, data))
                ans = input('  Shown in RViz (/table_boundary/markers). Save it? [Y/n]: ').strip().lower()
                if ans.startswith('n'):
                    print('  not saved; take more snapshots or q')
                    continue
                path = grip_store.save(data, node.get_parameter('boundary.file').value,
                                       header='# Written by `ros2 run ur7e table_boundary`: where the '
                                              'striker CENTER may go (base_link).\n')
                print(f'  saved to {path}')
                ok = True
                input('  Enter to quit (arm_controller_node shows it in RViz from now on): ')
                break
            snap = node.snapshot()
            if snap is None:
                print('  no point cloud received: is pick.launch.py running?')
                continue
            all_pts.append(snap[0])
            all_hsv.append(snap[1])
            cr = detect_crease(snap[0], snap[1], node.params('crease.', CreaseParams))
            if cr.ok and (best_crease is None or cr.num_points > best_crease.num_points):
                best_crease = cr
            print(f'  snapshot {len(all_pts)}: {len(snap[0])} points; red crease '
                  + (f'SEEN (front point {cr.front_x:.3f}, {cr.front_y:.3f})' if cr.ok
                     else f'not seen ({cr.reason[:90]})'))
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
