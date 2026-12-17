"""IMX219 / Jetson pipeline: link protocol, clock sync, fast detector, tracker core, UDP loopback.

No ROS, camera or Jetson needed:
    PYTHONPATH=src/ur7e:src/prediction:src/vision python3 -m pytest -q src/vision/test/test_imx219.py
"""

import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pytest

from vision import link_imx219 as link
from vision.aruco_layout import Layout
from vision.auto_calibration import pose_from_pnp
from vision.camera_imx219 import bgrx_array, load_params, parse_overrides
from vision.homography import CameraCalibration, plane_homography
from vision.jetson_tracker_imx219 import DEFAULTS, TrackerCore, state_message
from vision.puck_detector_imx219 import (FastPuckDetector, Track, measure, search_window,
                                         touches_edge)

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / 'src' / 'airhockey_bringup' / 'config'

# A wide-angle camera 0.6 m above the table centre, 1280x720, looking straight down.
SIZE = (1280, 720)
MATRIX = np.array([[520.0, 0, 642.0], [0, 520.0, 357.0], [0, 0, 1]])
WIDE = np.array([-0.32, 0.11, 0.0004, -0.0003, -0.018, 0.02, 0.01, -0.004])   # rational model
DOWN = cv2.Rodrigues(np.array([math.pi, 0.0, 0.0]))[0]
LAYOUT = Layout({'marker_side_m': 0.06, 'rail_height_m': 0.0158, 'puck_thickness_m': 0.0027,
                 'markers': [{'id': 0, 'center_xy_m': [-0.24, -0.233], 'rotation_deg': -90},
                             {'id': 1, 'center_xy_m': [0.24, 0.233], 'rotation_deg': 90}]})
PLANE_Z = 0.0027
GREEN = (60, 160, 40)          # BGR, OpenCV hue ~65
TABLE = (190, 196, 202)


def camera(xyz=(0.0, 0.0, 0.6)):
    return cv2.Rodrigues(DOWN)[0], -DOWN @ np.asarray(xyz, float)


def calibration(distortion=WIDE, xyz=(0.0, 0.0, 0.6)):
    rvec, tvec = camera(xyz)
    t, q = pose_from_pnp(rvec, tvec, LAYOUT.object_points, PLANE_Z)
    pose = {'child_frame': 'overhead_camera', 'translation': t, 'rotation_xyzw': q,
            'puck_plane_z': PLANE_Z, 'rms_reprojection_error_px': 0.0, 'marker_ids': [0, 1],
            'marker_centers_px': [[0, 0], [0, 0]]}
    return CameraCalibration(MATRIX, np.asarray(distortion, float), SIZE, pose,
                             plane_homography(MATRIX, t, q, PLANE_Z))


def project(points, distortion=WIDE):
    rvec, tvec = camera()
    pts = np.asarray(points, float).reshape(-1, 1, 3)
    return cv2.projectPoints(pts, rvec, tvec, MATRIX, np.asarray(distortion, float))[0].reshape(-1, 2)


def render(pucks, channels=4, radius=0.02, distortion=WIDE):
    """Table-coloured frame with green discs at table (x, y) (drawn through the lens model)."""
    image = np.full((SIZE[1], SIZE[0], 3), TABLE, np.uint8)
    angles = np.linspace(0, 2 * math.pi, 72, endpoint=False)
    for x, y in pucks:
        outline = project([(x + radius * math.cos(a), y + radius * math.sin(a), PLANE_Z)
                           for a in angles], distortion)
        cv2.fillPoly(image, [np.round(outline * 16).astype(np.int32)], GREEN, cv2.LINE_AA, shift=4)
    return cv2.cvtColor(image, cv2.COLOR_BGR2BGRA) if channels == 4 else image


def params(**overrides):
    p = {**DEFAULTS, 'table_length': 0.786, 'table_width': 0.396, 'puck_radius': 0.020,
         'camera.width': SIZE[0], 'camera.height': SIZE[1]}
    p.update(overrides)
    return p


# ---------------------------------------------------------------- protocol

def test_state_round_trip_and_foreign_datagrams():
    msg = link.StateMsg(frame_ns=123, read_wait_ns=4, status=2, detected=True, confidence=0.5,
                        u=10.5, v=20.25, radius_px=7.0, det_x=0.1, det_y=-0.2, x=0.11, y=-0.19,
                        vx=-2.5, vy=0.75, time_since_detection=math.inf,
                        covariance=[float(i) for i in range(16)])
    msg.session, msg.seq, msg.send_ns, msg.processing_ns = 7, 9, 456, 333
    data = link.pack_state(msg)
    assert len(data) == 258
    kind, back = link.unpack(data)
    assert kind == link.STATE and back == msg
    assert back.time_since_detection == math.inf and back.detected is True
    assert link.unpack(b'xx' + data[2:]) == (None, None)
    assert link.unpack(data[:10]) == (None, None)
    assert link.unpack(link.pack_json(link.HELLO, {'debug_fps': 15})) == (link.HELLO, {'debug_fps': 15})
    assert link.unpack(link.pack_pong(1, 2, 3, 4)) == (link.PONG, (1, 2, 3, 4))


def test_images_are_chunked_and_reassembled_in_any_order():
    data = bytes(range(256)) * 600                       # 153.6 kB -> 3 datagrams
    chunks = link.pack_image_chunks(5, 1000, link.IMAGE_RAW, data)
    assert len(chunks) == 3 and all(len(c) <= link.MAX_CHUNK + 64 for c in chunks)
    got = []
    pc = link.PcLink(listen_port=0, on_image=lambda *args: got.append(args))
    try:
        pc.clock.add(0, 500, 500, 0)                     # offset 500 ns
        for chunk in (chunks[2], chunks[0], chunks[1]):
            pc._image(link.unpack(chunk)[1])
    finally:
        pc.close()
    assert got == [(link.IMAGE_RAW, 500, data)]


def test_clock_sync_prefers_the_fastest_round_trip_and_follows_a_clock_step():
    offset = 5_000_000_000                               # jetson = pc + 5 s
    sync = link.ClockSync(window_s=5.0)
    assert sync.to_pc(1000) is None
    for pc0, up, down in ((0, 900_000, 100_000), (100_000_000, 150_000, 150_000),
                          (200_000_000, 50_000, 2_000_000)):
        j_recv = pc0 + up + offset
        assert sync.add(pc0, j_recv, j_recv + 20_000, pc0 + up + 20_000 + down)
    assert sync.rtt_ns == 300_000
    assert sync.offset_ns == offset                      # the symmetric sample wins
    assert sync.to_pc(offset + 7_000_000) == 7_000_000
    # a datagram proves the frame is no newer than its receipt minus its time on the Jetson
    assert sync.to_pc(offset + 7_000_000, send_ns=offset + 9_000_000, pc_recv_ns=8_000_000) == 6_000_000
    # the PC clock is stepped 50 ms (NTP): the old samples are dropped at once
    pc0 = 300_000_000
    sync.add(pc0, pc0 + 100_000 + offset - 50_000_000, pc0 + 120_000 + offset - 50_000_000,
             pc0 + 220_000)
    assert sync.resets == 1 and sync.offset_ns == offset - 50_000_000
    assert not sync.add(10, 0, 100, 20)                  # negative round trip: impossible


def test_params_load_like_ros_and_the_shipped_files_parse(tmp_path):
    first = tmp_path / 'a.yaml'
    first.write_text('/**:\n  ros__parameters:\n    table_length: 1.0\n    play_box:\n      x_min: -0.3\n'
                     'other_node:\n  ros__parameters:\n    table_length: 9.0\n')
    second = tmp_path / 'b.yaml'
    second.write_text('jetson_tracker_imx219:\n  ros__parameters:\n    table_length: 2.0\n'
                      '    camera.fps: 60\n')
    p = load_params([first, second], 'jetson_tracker_imx219')
    assert p == {'table_length': 2.0, 'play_box.x_min': -0.3, 'camera.fps': 60}
    assert parse_overrides(['hsv_low=[40, 90, 40]', 'camera.source=file:a.mp4']) == {
        'hsv_low': [40, 90, 40], 'camera.source': 'file:a.mp4'}
    with pytest.raises(ValueError):
        parse_overrides(['nonsense'])

    shipped = load_params([CONFIG / 'table.yaml', CONFIG / 'vision_imx219.yaml',
                           CONFIG / 'camera_imx219.yaml'], 'jetson_tracker_imx219')
    assert set(shipped) - set(DEFAULTS) <= {'corner_radius', 'goal_width', 'paddle_radius',
                                            'defense_line_x', 'strike_travel'}
    merged = {**DEFAULTS, **shipped}
    assert (merged['camera.width'], merged['camera.height'], merged['camera.fps']) == (1280, 720, 60)
    pc = load_params([CONFIG / 'camera_imx219.yaml'], 'puck_tracker_node')
    assert pc['link.jetson_host'] == link.JETSON_USB_IP and pc['link.listen_port'] == link.PC_PORT
    arm = load_params([REPO / 'src' / 'ur7e' / 'config' / 'ur7e.yaml'], 'jetson_tracker_imx219')
    assert arm['play_box.x_min'] < arm['play_box.x_max']


def test_bgrx_buffers_with_padded_rows():
    rows = np.arange(3 * 24, dtype=np.uint8).reshape(3, 24)     # 5 px of BGRx + 4 padding bytes
    image = bgrx_array(rows.tobytes(), 5, 3)
    assert image.shape == (3, 5, 4) and image[2, 4].tolist() == rows[2, 16:20].tolist()
    with pytest.raises(ValueError):
        bgrx_array(bytes(10), 5, 3)


# ---------------------------------------------------------------- detection

def test_search_window_grows_with_time_and_gives_up_when_large():
    track = Track(600.0, 300.0, 12.0, 1.0)
    small = search_window(track, 1.0 + 1 / 60, SIZE, 0.02, 6.0)
    bigger = search_window(track, 1.0 + 3 / 60, SIZE, 0.02, 6.0)
    assert small[0] < 600 < small[2] and small[1] < 300 < small[3]
    assert bigger[2] - bigger[0] > small[2] - small[0]
    # 6 m/s for 1/60 s is 10 cm = 5 puck radii = 60 px: the window must reach past that
    assert small[2] - 600 > 60 + 12
    assert search_window(track, 1.5, SIZE, 0.02, 6.0) is None
    corner = search_window(Track(3.0, 2.0, 10.0, 0.0), 0.0, SIZE, 0.02, 6.0)
    assert corner[:2] == (0, 0)


@pytest.mark.parametrize('channels', [3, 4])
def test_window_and_half_size_scan_agree_with_the_full_frame(channels):
    truth = [(0.12, -0.05), (-0.33, 0.15)]                  # one near a corner of the view
    frame = render(truth, channels)
    cv2.rectangle(frame, (100, 600), (300, 604), GREEN + (255,) * (channels - 3), -1)  # tape
    detector = FastPuckDetector([45, 100, 40], [85, 255, 255], 3, 60, 0.25, 0.25, 0.5)
    full = detector.candidates_in(frame)
    scan = detector.scan(frame)
    assert len(full) == len(scan) == 2
    for a, b in zip(sorted(full, key=lambda d: d.u), sorted(scan, key=lambda d: d.u)):
        assert (a.u, a.v) == pytest.approx((b.u, b.v), abs=0.05)
        assert a.area_radius == pytest.approx(b.area_radius, abs=0.05)
    puck = max(full, key=lambda d: d.u)
    window = search_window(Track(puck.u - 20, puck.v + 15, puck.area_radius, 0.0), 1 / 60,
                           SIZE, 0.02, 6.0)
    inside = detector.candidates_in(frame, window)
    assert len(inside) == 1 and not touches_edge(inside[0], window, SIZE)
    assert (inside[0].u, inside[0].v) == pytest.approx((puck.u, puck.v), abs=1e-9)
    clipped = (int(puck.u), 0, SIZE[0], SIZE[1])                 # cuts the puck in half
    assert touches_edge(detector.candidates_in(frame, clipped)[0], clipped, SIZE)


def test_measure_converges_where_the_default_undistortion_does_not():
    cal = calibration()
    worst_new = worst_old = 0.0
    for x in (-0.39, 0.0, 0.39):
        for y in (-0.19, 0.0, 0.19):
            u, v = project([(x, y, PLANE_Z)])[0]
            r_px = np.linalg.norm(project([(x + 0.02, y, PLANE_Z)])[0] - (u, v))
            mx, my, radius = measure(cal, u, v, r_px)
            worst_new = max(worst_new, math.dist((mx, my), (x, y)))
            worst_old = max(worst_old, math.dist(cal.measurements(u, v, r_px)[:2], (x, y)))
            assert radius == pytest.approx(0.02, rel=0.15)   # lens scale differs by direction
    assert worst_new < 0.0002                     # 0.2 mm everywhere on the table
    assert worst_old > 2 * worst_new


# ---------------------------------------------------------------- tracking

def puck_path(t):
    """Incoming at 2.7 m/s with a side-wall bounce, then hit back at 4 m/s at t = 0.25 s."""
    side = 0.396 / 2 - 0.02
    if t <= 0.25:
        x, y, vx, vy = 0.30 - 2.4 * t, 0.05 + 1.2 * t, -2.4, 1.2
    else:                                         # unfolded coordinates, mirrored below
        x0, y0 = 0.30 - 2.4 * 0.25, 0.05 + 1.2 * 0.25
        x, y, vx, vy = x0 + 4.0 * (t - 0.25), y0 - 0.5 * (t - 0.25), 4.0, -0.5
    if y > side:                                  # mirror at the wall y = +side
        y, vy = 2 * side - y, -vy
    return x, y, vx, vy


def test_tracker_core_follows_a_fast_bouncing_hit_puck_mostly_in_windows():
    core = TrackerCore(params(), calibration())
    errors, speeds = [], []
    for i in range(int(0.40 * 60)):
        t = 10.0 + i / 60
        x, y, vx, vy = puck_path(i / 60)
        result = core.process(render([(x, y)]), t, debug=(i % 5 == 0))
        assert result.index is not None
        errors.append(math.dist(result.detections[result.index][1], (x, y)))
        if result.status == 2 and i > 5 and abs(i / 60 - 0.25) > 0.07:
            speeds.append(math.dist(result.state[2:], (vx, vy)))
    assert max(errors) < 0.001                     # every frame measured to 1 mm
    assert np.median(speeds) < 0.15                # velocity once settled
    assert core.window_frames >= 0.85 * core.frames
    msg = state_message(result, 123, 4)
    assert msg.detected and msg.status == 2 and msg.frame_ns == 123


def test_tracker_core_rejects_off_table_blobs_and_loses_the_puck():
    core = TrackerCore(params(), calibration())
    result = core.process(render([(0.0, 0.0)]), 0.0, debug=True)
    assert result.index is not None and result.scanned
    result = core.process(render([(0.0, 0.30)]), 1 / 60, debug=True)   # beyond the side wall
    assert result.index is None and any(r[3] == 'off table' for r in result.rejected)
    core.process(render([]), 0.5)
    assert core.filter.status == core.filter.LOST and core.track is None
    with pytest.raises(RuntimeError):
        core.process(np.zeros((480, 640, 4), np.uint8), 1.0)


# ---------------------------------------------------------------- the link, end to end

def test_jetson_to_pc_over_udp_loopback():
    states, poses = [], []
    pc = link.PcLink('127.0.0.1', 1, listen_port=0, ping_period=0.01,
                     on_state=lambda m, stamp, recv: states.append((m, stamp, recv)),
                     on_pose=poses.append)
    pc_port = pc.endpoint.sock.getsockname()[1]
    jetson = link.JetsonLink(listen_port=0, pc_host='127.0.0.1', pc_port=pc_port)
    pc.jetson = ('127.0.0.1', jetson.endpoint.sock.getsockname()[1])
    jetson.start()
    pc.set_requests(debug_fps=15.0)
    pc.start()
    try:
        deadline = time.monotonic() + 3.0
        while not (pc.clock.synced and jetson.pc_listening()) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert pc.clock.synced and jetson.wants('debug_fps') == 15.0
        sent = []
        for i in range(20):
            frame_ns = time.monotonic_ns() - 5_000_000          # delivered 5 ms ago
            sent.append(time.time_ns() - 5_000_000)
            jetson.send_state(link.StateMsg(frame_ns=frame_ns, status=2, x=0.01 * i))
            time.sleep(0.002)
        jetson.send_json(link.POSE, {'version': 1})
        while len(states) < 20 and time.monotonic() < deadline + 1:
            time.sleep(0.01)
    finally:
        pc.close()
        jetson.close()
    assert [m.x for m, _, _ in states] == pytest.approx([0.01 * i for i in range(20)])
    assert pc.dropped == 0 and poses == [{'version': 1}]
    tolerance = 0.040e9 if sys.platform == 'win32' else 0.003e9   # Windows clocks tick at 16 ms
    for (_, stamp, recv), expected in zip(states, sent):
        assert abs(stamp - expected) < tolerance
        assert stamp < recv
    assert all(b[1] > a[1] for a, b in zip(states, states[1:]))   # strictly increasing stamps
