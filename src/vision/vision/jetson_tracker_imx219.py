#!/usr/bin/env python3
"""JETSON: track the puck with the IMX219 at 60 fps and stream it to the lab PC. No ROS.

The Jetson half of the IMX219 pipeline (the PC half is puck_tracker_node_imx219.py):

    IMX219 --CSI--> camera_imx219 (hardware ISP, BGRx) --> FastPuckDetector (search window)
      --> pixels -> table (wide-lens undistortion + homography) --> PuckKalmanFilter
      --> link_imx219 UDP datagram per frame --USB-C--> lab PC --> /vision/puck_state

Detection, gates and filter are those of puck_tracker_node.py (same parameter names, the
same kalman.py, homography.py, auto_calibration.py); only capture, search and transport
are new. Run from the repository root on the Jetson:

    PYTHONPATH=src/vision python3 -m vision.jetson_tracker_imx219
    python3 src/vision/vision/jetson_tracker_imx219.py --table-config table_live.yaml
    python3 src/vision/vision/jetson_tracker_imx219.py -p camera.exposure_us=2000 -p hsv_low=[40,90,40]
    python3 src/vision/vision/jetson_tracker_imx219.py --webcam      # lab USB webcam on the Jetson

Settings (ROS 2 parameter files, read without ROS; later files win, -p wins over all):
    src/airhockey_bringup/config/table.yaml           /** (same file as the PC)
    src/airhockey_bringup/config/vision_imx219.yaml   jetson_tracker_imx219: detector + filter
    src/airhockey_bringup/config/camera_imx219.yaml   jetson_tracker_imx219: camera + link
    src/ur7e/config/ur7e.yaml                         play_box.* only (drawn on the debug view)
Calibration: src/vision/calibration/intrinsics_imx219.yaml, camera_pose_imx219.yaml and
marker_layout.yaml (made by calibration/calibrate_*_imx219.py).

The camera pose is re-measured from the two table tags every second (auto calibration),
like puck_tracker_node, and sent to the PC, which publishes the TF and TableCalibration.
"""

import argparse
from dataclasses import dataclass, field
import math
from pathlib import Path
import signal
import sys
import threading
import time

if __package__ in (None, ''):                 # run as a script: make `import vision.x` work
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from vision.aruco_layout import Layout  # noqa: E402
from vision.auto_calibration import AutoCalibrator, pose_change  # noqa: E402
from vision.camera_imx219 import (CAMERA_DEFAULTS, load_params, open_capture,  # noqa: E402
                                  parse_overrides)
from vision.homography import CameraCalibration  # noqa: E402
from vision.kalman import PuckKalmanFilter  # noqa: E402
from vision import link_imx219 as link  # noqa: E402
from vision.puck_detector_imx219 import (FastPuckDetector, Track, measure,  # noqa: E402
                                         search_window, touches_edge)
from vision import puck_detector_imx219 as search  # noqa: E402

NODE = 'jetson_tracker_imx219'
REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / 'src' / 'airhockey_bringup' / 'config'
CALIBRATION = REPO / 'src' / 'vision' / 'calibration'

DEFAULTS = {
    **CAMERA_DEFAULTS,
    'max_reprojection_error_px': 2.0,
    'table_length': 0.0, 'table_width': 0.0, 'puck_radius': 0.0,
    'hsv_low': [45, 100, 55], 'hsv_high': [85, 255, 255],
    'min_radius_px': 3.0, 'max_radius_px': 60.0, 'min_fill': 0.25, 'min_circularity': 0.25,
    'size_ratio_min': 0.5, 'size_ratio_max': 2.5,
    'process_noise': 0.5, 'measurement_noise': 0.002, 'lost_timeout': 0.20,
    'acquire_samples': 3, 'wall_restitution': 1.0, 'linear_drag': 0.0,
    'wall_restitution_std': 0.0,
    # Search window: set by the SEARCH_* constants at the top of puck_detector_imx219.py
    # (these names only allow a one-off -p override).
    'detector.roi_tracking': search.SEARCH_WINDOW, 'detector.scan_scale': search.SCAN_SCALE,
    'detector.max_speed': search.SEARCH_MAX_SPEED, 'detector.roi_margin_px': search.SEARCH_MARGIN_PX,
    'auto_calibration.enabled': True, 'auto_calibration.period': 1.0,
    'auto_calibration.window': 5, 'auto_calibration.jump_px': 3.0,
    'link.listen_port': link.JETSON_PORT, 'link.pc_host': link.PC_USB_IP,
    'link.pc_port': link.PC_PORT,
    'debug.jpeg_quality': 70, 'image.jpeg_quality': 90,
    'play_box.goal_corner_cut': 0.0,
    'play_box.x_min': 0.0, 'play_box.x_max': 0.0, 'play_box.y_min': 0.0, 'play_box.y_max': 0.0,
}

STATUS_TEXT = {0: 'LOST', 1: 'ACQUIRING', 2: 'TRACKING'}


@dataclass
class Result:
    """One processed frame."""
    detections: list = field(default_factory=list)   # [(Detection, (x, y))] that passed
    index: int = None                                 # the one the filter used
    rejected: list = None                             # [(u, v, r, reason)] in debug frames
    window: tuple = None                              # searched window, None = full scan
    scanned: bool = False
    status: int = 0
    state: tuple = (0.0, 0.0, 0.0, 0.0)
    covariance: list = field(default_factory=lambda: [0.0] * 16)
    time_since_detection: float = math.inf


class TrackerCore:
    """Frame -> detections -> filter. No camera, network or threads (tests drive it)."""

    def __init__(self, p, calibration: CameraCalibration):
        self.length, self.width, self.radius = p['table_length'], p['table_width'], p['puck_radius']
        if not (0 < 2 * self.radius < min(self.length, self.width) < math.inf and
                0 < p['size_ratio_min'] < 1 < p['size_ratio_max'] < math.inf):
            raise ValueError('set measured puck radius and table dimensions (table.yaml)')
        self.calibration = calibration
        self.detector = FastPuckDetector(p['hsv_low'], p['hsv_high'], p['min_radius_px'],
                                         p['max_radius_px'], p['min_fill'], p['min_circularity'],
                                         p['detector.scan_scale'])
        self.size_range = (p['size_ratio_min'] * self.radius, p['size_ratio_max'] * self.radius)
        self.filter = PuckKalmanFilter(p['process_noise'], p['measurement_noise'], p['lost_timeout'],
                                       p['acquire_samples'], p['wall_restitution'],
                                       p['linear_drag'], p['wall_restitution_std'])
        self.roi_tracking = bool(p['detector.roi_tracking'])
        self.max_speed = float(p['detector.max_speed'])
        self.margin = float(p['detector.roi_margin_px'])
        if not self.max_speed > 0:
            raise ValueError('detector.max_speed must be positive')
        self.track = None
        self.frames = self.window_frames = 0

    def _measure(self, found, calibration, side_wall, rejected):
        """Same gates as puck_tracker_node.on_frame: size on the table, inside the table."""
        passed = []
        for candidate in found:
            try:
                x, y, radius = measure(calibration, candidate.u, candidate.v, candidate.area_radius)
            except ValueError:
                if rejected is not None:
                    rejected.append((candidate.u, candidate.v, candidate.radius, 'no table hit'))
                continue
            size_ok = self.size_range[0] <= radius <= self.size_range[1]
            if size_ok and abs(x) <= self.length / 2 + 0.004 and abs(y) <= side_wall + 0.004:
                passed.append((candidate, (x, min(side_wall, max(-side_wall, y)))))
            elif rejected is not None:
                reason = f'size {200 * radius:.1f}cm' if not size_ok else 'off table'
                rejected.append((candidate.u, candidate.v, candidate.radius, reason))
        return passed

    def process(self, image, stamp, debug=False):
        """``image`` BGR or BGRx at the calibrated size, ``stamp`` in seconds."""
        calibration = self.calibration                 # auto calibration may swap it
        h, w = image.shape[:2]
        if (w, h) != calibration.size:
            raise RuntimeError(f'frame {w}x{h} does not match the intrinsics '
                               f'{calibration.size[0]}x{calibration.size[1]}')
        side_wall = self.width / 2 - self.radius
        result = Result(rejected=[] if debug else None)
        self.frames += 1
        if self.roi_tracking and self.track is not None:
            result.window = search_window(self.track, stamp, (w, h), self.radius,
                                          self.max_speed, self.margin)
        if result.window is not None:
            found = self.detector.candidates_in(image, result.window, result.rejected)
            if not any(touches_edge(d, result.window, (w, h)) for d in found):
                result.detections = self._measure(found, calibration, side_wall, result.rejected)
        if result.detections:
            self.window_frames += 1
        else:                                          # nothing usable in the window: whole frame
            result.scanned = True
            found = self.detector.scan(image, result.rejected)
            result.detections = self._measure(found, calibration, side_wall, result.rejected)

        f = self.filter
        result.index = f.update(stamp, [xy for _, xy in result.detections], side_wall)
        if result.index is not None:
            hit = result.detections[result.index][0]
            self.track = Track(hit.u, hit.v, max(hit.area_radius, 1.0), stamp)
        elif f.status == f.LOST:
            self.track = None
        result.status = f.status
        result.state = tuple(f.state.tolist())
        result.covariance = f.covariance.ravel().tolist()
        result.time_since_detection = f.time_since_detection
        return result


def state_message(result: Result, frame_ns, read_wait_ns):
    msg = link.StateMsg(frame_ns=frame_ns, read_wait_ns=read_wait_ns, status=result.status,
                        covariance=result.covariance,
                        time_since_detection=result.time_since_detection)
    msg.x, msg.y, msg.vx, msg.vy = result.state
    if result.index is not None:
        hit, (msg.det_x, msg.det_y) = result.detections[result.index]
        msg.detected, msg.confidence = True, hit.confidence
        msg.u, msg.v, msg.radius_px = hit.u, hit.v, hit.radius
    return msg


def draw_debug(image, result: Result, scale, box_pixels=None, box_label='', fps=None):
    """Scaled BGR view: green = blob used, yellow = passed but not used, red = rejected
    (with the reason), cyan = searched window, plus the filtered state (as puck_tracker_node)."""
    img = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if box_pixels is not None:
        pts = (box_pixels * scale).astype(np.int32).reshape(-1, 1, 2)
        overlay = img.copy()
        cv2.fillPoly(overlay, [pts], (60, 220, 60))
        cv2.addWeighted(overlay, 0.18, img, 0.82, 0, img)
        cv2.polylines(img, [pts], True, (60, 255, 60), 1, cv2.LINE_AA)
        top = pts[:, 0, :][np.argmin(pts[:, 0, 1])]
        cv2.putText(img, box_label, (int(top[0]) - 100, int(top[1]) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 255, 60), 1, cv2.LINE_AA)
    if result.window is not None:
        x0, y0, x1, y1 = (int(c * scale) for c in result.window)
        cv2.rectangle(img, (x0, y0), (x1, y1), (255, 200, 0), 1)

    def circle(u, v, r, colour, label=None):
        c = (int(u * scale), int(v * scale))
        cv2.circle(img, c, max(2, int(r * scale)), colour, 1)
        if label:
            cv2.putText(img, label, (c[0] + int(r * scale) + 3, c[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1, cv2.LINE_AA)

    for u, v, r, reason in result.rejected or []:
        circle(u, v, r, (0, 0, 255), reason)
    for i, (hit, _) in enumerate(result.detections):
        circle(hit.u, hit.v, hit.radius, (0, 255, 0) if i == result.index else (0, 255, 255),
               f'{hit.confidence:.2f}')
    x, y, vx, vy = result.state
    text = (f'{STATUS_TEXT.get(result.status, result.status)}  x {x:+.3f} y {y:+.3f} m  '
            f'vx {vx:+.2f} vy {vy:+.2f} m/s  unseen {min(result.time_since_detection, 99):.2f}s'
            f'{"  SCAN" if result.scanned else ""}{f"  {fps:.0f} fps" if fps else ""}')
    cv2.rectangle(img, (0, 0), (img.shape[1], 20), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (0, 255, 0) if result.status == 2 else (0, 165, 255), 1, cv2.LINE_AA)
    return img


def webcam_controls(p):
    """V4L2 controls for the lab's USB webcam from camera.yaml (as puck_tracker_node)."""
    controls = {}
    if p.get('camera.power_line_hz'):
        controls['power_line_frequency'] = {50: 1, 60: 2}[p['camera.power_line_hz']]
    if p.get('camera.white_balance_k'):
        controls['white_balance_automatic'] = 0
        controls['white_balance_temperature'] = p['camera.white_balance_k']
    if p.get('camera.exposure_100us'):
        controls['auto_exposure'] = 1
        controls['exposure_time_absolute'] = p['camera.exposure_100us']
    if p.get('camera.gain', -1) >= 0:
        controls['gain'] = p['camera.gain']
    return controls


def max_temperature_c():
    temps = []
    for zone in Path('/sys/class/thermal').glob('thermal_zone*/temp'):
        try:
            temps.append(int(zone.read_text()) / 1000)
        except (OSError, ValueError):
            pass
    return max(temps) if temps else None


class JetsonTracker:
    def __init__(self, p, intrinsics_path, pose_path, layout_path, log=print):
        self.p, self.log = p, log
        calibration = CameraCalibration.load(intrinsics_path, pose_path, p['max_reprojection_error_px'])
        size = (int(p['camera.width']), int(p['camera.height']))
        if calibration.size != size:
            raise ValueError(f'camera.width/height {size[0]}x{size[1]} must match the intrinsics '
                             f'{calibration.size[0]}x{calibration.size[1]} ({intrinsics_path})')
        self.core = TrackerCore(p, calibration)
        self.box_edge, self.box_pixels, self.box_label = None, None, ''
        box = [float(p[f'play_box.{k}']) for k in ('x_min', 'x_max', 'y_min', 'y_max')]
        if any(box) and box[0] < box[1] and box[2] < box[3]:
            x0, x1, y0, y1 = box
            corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
            d = p['play_box.goal_corner_cut']
            if d:
                if not 0 < d < min(x1-x0, (y1-y0)/2):
                    raise ValueError('invalid play_box.goal_corner_cut')
                corners = [(x0+d, y0), (x1, y0), (x1, y1), (x0+d, y1),
                           (x0, y1-d), (x0, y0+d), (x0+d, y0)]
            self.box_edge = [(ax + (bx - ax) * t / 20, ay + (by - ay) * t / 20, 0.0)
                             for (ax, ay), (bx, by) in zip(corners, corners[1:]) for t in range(20)]
            self.box_pixels = calibration.project(self.box_edge)
            self.box_label = f'play box x {x0:+.3f}..{x1:+.3f} y {y0:+.3f}..{y1:+.3f}'
        self.auto = None
        if p['auto_calibration.enabled']:
            self.auto = AutoCalibrator(Layout.load(layout_path), calibration,
                                       p['auto_calibration.window'], p['auto_calibration.jump_px'],
                                       p['max_reprojection_error_px'])
        self.link = link.JetsonLink(int(p['link.listen_port']), p['link.pc_host'],
                                    int(p['link.pc_port']))
        self.pose_version = 1
        self.running = True
        self.latest_image = None
        self.pending = None                    # (image, result, frame_ns, debug?, raw?)
        self.image_event = threading.Event()
        self.fps = 0.0

    # -- background work ------------------------------------------------------------

    def pose_message(self):
        cal, p = self.core.calibration, self.p
        pose = cal.pose
        return {'version': self.pose_version, 'child_frame': pose.get('child_frame', 'overhead_camera'),
                'translation': list(pose['translation']), 'rotation_xyzw': list(pose['rotation_xyzw']),
                'puck_plane_z': float(pose.get('puck_plane_z', 0.0)),
                'rms_reprojection_error_px': float(pose['rms_reprojection_error_px']),
                'marker_ids': list(pose.get('marker_ids', [])),
                'marker_centers_px': [list(c) for c in pose.get('marker_centers_px', [])],
                'homography': cal.homography.ravel().tolist(), 'image_size': list(cal.size),
                'table_length': p['table_length'], 'table_width': p['table_width'],
                'puck_radius': p['puck_radius']}

    def auto_calibration_loop(self):
        """As puck_tracker_node: re-solve the camera pose from the two tags every period."""
        warned = 0.0
        while self.running:
            time.sleep(float(self.p['auto_calibration.period']))
            image = self.latest_image
            if image is None:
                continue
            if image.ndim == 3 and image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            old = self.core.calibration
            new = self.auto.add_frame(image)
            if new is None:
                if time.monotonic() - warned > 30:
                    warned = time.monotonic()
                    self.log(f'auto calibration paused: {self.auto.last_error}')
                continue
            if self.box_edge is not None:
                self.box_pixels = new.project(self.box_edge)
            self.core.calibration = new         # one reference swap: process() sees old or new
            self.pose_version += 1
            self.link.send_json(link.POSE, self.pose_message())
            move, turn = pose_change(old, new)
            if move > 0.003 or turn > 0.3:
                self.log(f'camera moved {move * 1000:.0f} mm / {turn:.1f} deg: calibration updated '
                         f'({new.pose["rms_reprojection_error_px"]:.2f} px tag fit)')

    def image_loop(self):
        """JPEG-encode debug views / raw frames the PC asked for, off the tracking thread."""
        while self.running:
            if not self.image_event.wait(0.5):
                continue
            self.image_event.clear()
            pending, self.pending = self.pending, None
            if pending is None:
                continue
            image, result, frame_ns, debug, raw = pending
            if debug:
                scale = float(self.link.requests.get('debug_scale', 0.5))
                view = draw_debug(image, result, min(max(scale, 0.1), 1.0), self.box_pixels,
                                  self.box_label, self.fps)
                ok, jpeg = cv2.imencode('.jpg', view, [cv2.IMWRITE_JPEG_QUALITY,
                                                       int(self.p['debug.jpeg_quality'])])
                if ok:
                    self.link.send_image(link.IMAGE_DEBUG, frame_ns, jpeg.tobytes())
            if raw:
                bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR) if image.shape[2] == 4 else image
                ok, jpeg = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY,
                                                      int(self.p['image.jpeg_quality'])])
                if ok:
                    self.link.send_image(link.IMAGE_RAW, frame_ns, jpeg.tobytes())

    # -- main loop ------------------------------------------------------------------

    def run(self, capture):
        self.link.start()
        threads = [threading.Thread(target=self.image_loop, daemon=True)]
        if self.auto is not None:
            threads.append(threading.Thread(target=self.auto_calibration_loop, daemon=True))
        for thread in threads:
            thread.start()
        self.log(f'tracking from {capture.description}, sending to '
                 f'{self.link.peer[0]}:{self.link.peer[1]} (or whoever says HELLO on '
                 f'UDP {self.p["link.listen_port"]})')
        stats = {'frames': 0, 'proc': [], 'wait': [], 'pts': [], 'detected': 0, 'windowed': 0}
        stats_start = time.monotonic()
        next_status, next_pose, next_print = stats_start + 1.0, stats_start, stats_start + 5.0
        last_debug = last_raw = 0.0
        dropped_before = 0
        was_listening = False
        try:
            while self.running:
                frame = capture.read()
                debug_fps, raw_fps = self.link.wants('debug_fps'), self.link.wants('image_fps')
                now = time.monotonic()
                debug = debug_fps > 0 and now - last_debug >= 1.0 / debug_fps
                raw = raw_fps > 0 and now - last_raw >= 1.0 / raw_fps
                result = self.core.process(frame.image, frame.stamp_ns * 1e-9, debug)
                self.link.send_state(state_message(result, frame.stamp_ns, frame.wait_ns))
                processing_ns = time.monotonic_ns() - frame.stamp_ns
                self.latest_image = frame.image
                if debug or raw:
                    last_debug = now if debug else last_debug
                    last_raw = now if raw else last_raw
                    self.pending = (frame.image, result, frame.stamp_ns, debug, raw)
                    self.image_event.set()

                stats['frames'] += 1
                stats['proc'].append(processing_ns / 1e6)
                stats['wait'].append(frame.wait_ns / 1e6)
                stats['detected'] += result.index is not None
                stats['windowed'] += not result.scanned
                if frame.pts_age_ns is not None:
                    stats['pts'].append(frame.pts_age_ns / 1e6)
                listening = self.link.pc_listening()
                if listening and not was_listening:         # a PC (re)appeared: pose at once
                    next_pose = now
                was_listening = listening
                if now >= next_pose:
                    self.link.send_json(link.POSE, self.pose_message())
                    next_pose = now + 2.0
                if now >= next_status:
                    elapsed = max(now - stats_start, 1e-3)
                    stats_start = now
                    n = max(stats['frames'], 1)
                    self.fps = stats['frames'] / elapsed
                    proc = sorted(stats['proc']) or [0.0]
                    status = {
                        'fps': round(self.fps, 1),
                        'processing_ms': round(sum(proc) / len(proc), 3),
                        'processing_p99_ms': round(proc[min(len(proc) - 1, int(0.99 * len(proc)))], 3),
                        'wait_ms': round(sum(stats['wait']) / n, 3),
                        'window_share': round(stats['windowed'] / n, 3),
                        'detect_share': round(stats['detected'] / n, 3),
                        'dropped': capture.dropped - dropped_before,
                        'pts_age_ms': round(sum(stats['pts']) / len(stats['pts']), 2) if stats['pts'] else None,
                        'temp_c': max_temperature_c(), 'camera': capture.description,
                        'pc_listening': self.link.pc_listening(),
                    }
                    dropped_before = capture.dropped
                    self.link.send_json(link.STATUS, status)
                    if now >= next_print:
                        self.log(f'{status["fps"]:.1f} fps, {status["processing_ms"]:.2f} ms/frame '
                                 f'(p99 {status["processing_p99_ms"]:.2f}), window '
                                 f'{100 * status["window_share"]:.0f}%, puck seen '
                                 f'{100 * status["detect_share"]:.0f}%, dropped {status["dropped"]}, '
                                 f'{STATUS_TEXT[result.status]}, PC '
                                 f'{"connected" if status["pc_listening"] else "not heard from"}')
                        next_print = now + 5.0
                    stats = {'frames': 0, 'proc': [], 'wait': [], 'pts': [], 'detected': 0, 'windowed': 0}
                    next_status = now + 1.0
        except EOFError:
            self.log('end of the video')
        finally:
            self.running = False
            self.link.send_state(link.StateMsg(frame_ns=time.monotonic_ns()))   # LOST
            self.link.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--table-config', default=str(CONFIG / 'table.yaml'))
    parser.add_argument('--vision-config', default=str(CONFIG / 'vision_imx219.yaml'))
    parser.add_argument('--camera-config', default=str(CONFIG / 'camera_imx219.yaml'))
    parser.add_argument('--arm-config', default=str(REPO / 'src' / 'ur7e' / 'config' / 'ur7e.yaml'),
                        help="only play_box.* is used, for the debug view ('' = none)")
    parser.add_argument('--intrinsics', default=None)
    parser.add_argument('--camera-pose', default=None)
    parser.add_argument('--marker-layout', default=None,
                        help='default: marker_layout.yaml next to the camera pose')
    parser.add_argument('--source', help='argus | argus-opencv | v4l2:<device> | file:<video>')
    parser.add_argument('--pc-host', help='where to send before the PC says HELLO '
                        f'(default {link.PC_USB_IP}, the PC end of the USB link)')
    parser.add_argument('--webcam', action='store_true',
                        help='use the lab USB webcam on the Jetson with its existing settings '
                             '(vision.yaml, camera.yaml, intrinsics.yaml, camera_pose.yaml)')
    parser.add_argument('--no-auto-calibration', action='store_true')
    parser.add_argument('--realtime', action='store_true', help='file sources: replay at camera speed')
    parser.add_argument('-p', '--param', action='append', default=[], metavar='NAME=VALUE')
    args = parser.parse_args(argv)

    def log(text):
        print(time.strftime('%H:%M:%S'), text, flush=True)

    try:
        if args.webcam:
            files = [args.table_config, str(CONFIG / 'vision.yaml'), str(CONFIG / 'camera.yaml')]
            p = {**DEFAULTS, **load_params(files, 'puck_tracker_node')}
            p['camera.source'] = f'v4l2:{p.get("camera.device", "auto")}'
            intrinsics = args.intrinsics or CALIBRATION / 'intrinsics.yaml'
            pose = args.camera_pose or CALIBRATION / 'camera_pose.yaml'
        else:
            p = {**DEFAULTS, **load_params([args.table_config, args.vision_config,
                                            args.camera_config], NODE)}
            intrinsics = args.intrinsics or CALIBRATION / 'intrinsics_imx219.yaml'
            pose = args.camera_pose or CALIBRATION / 'camera_pose_imx219.yaml'
        if args.arm_config:
            arm = load_params([args.arm_config], NODE)
            p.update({k: v for k, v in arm.items() if k.startswith('play_box.')})
        if args.source:
            p['camera.source'] = args.source
        if args.pc_host:
            p['link.pc_host'] = args.pc_host
        if args.no_auto_calibration:
            p['auto_calibration.enabled'] = False
        p.update(parse_overrides(args.param))
        layout = args.marker_layout or Path(pose).expanduser().parent / 'marker_layout.yaml'
        for path, what in ((intrinsics, 'calibration/calibrate_intrinsics_imx219.py'),
                           (pose, 'calibration/calibrate_extrinsics_imx219.py')):
            if not Path(path).expanduser().is_file():
                raise FileNotFoundError(f'{path} is missing: run {what} first')
        tracker = JetsonTracker(p, intrinsics, pose, layout, log)
        capture = open_capture(p, log, realtime_files=args.realtime)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        print(f'jetson_tracker_imx219: {error}', file=sys.stderr)
        return 1

    if args.webcam:
        from vision.usb_camera import set_controls
        controls = webcam_controls(p)
        if controls:
            log(f'webcam settings: {set_controls(p.get("camera.device", "auto"), controls)}')
    sys.setswitchinterval(0.001)      # hand the GIL to the camera callback quickly
    signal.signal(signal.SIGTERM, lambda *_: setattr(tracker, 'running', False))
    try:
        tracker.run(capture)
    except KeyboardInterrupt:
        pass
    except RuntimeError as error:     # the camera stopped: exit non-zero so systemd restarts us
        print(f'jetson_tracker_imx219: {error}', file=sys.stderr)
        return 1
    finally:
        capture.release()
    return 0


if __name__ == '__main__':
    sys.exit(main())
