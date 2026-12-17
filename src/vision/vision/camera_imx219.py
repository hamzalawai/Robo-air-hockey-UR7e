"""Open the overhead IMX219 CSI camera on the Jetson (Seeed IMX219-130, 1280x720 at 60 fps).

The IMX219 counterpart of usb_camera.py, shared by jetson_tracker_imx219.py,
check_camera_imx219.py and the *_imx219 calibration scripts, so they all use the capture
mode the intrinsics were measured in. No ROS imports.

Pipeline (the ISP, scaler and colour conversion run in NVIDIA hardware, not on the CPU):

    nvarguscamerasrc (fixed short exposure, no temporal noise reduction)
      -> NV12 in NVMM memory -> nvvidconv (VIC: NV12 -> BGRx) -> appsink (newest frame only)

Frames are BGRx (4 channels, H x W x 4): converting to 3-channel BGR in GStreamer
(videoconvert) costs several ms of CPU per 720p frame, and the tracker only converts the
small search window around the puck (puck_detector_imx219.py).

Sources (``camera.source`` or ``--source``):
    argus            the CSI camera through PyGObject (python3-gi). Each frame is stamped in
                     the GStreamer thread the moment it arrives, and AE/AWB can be locked
                     after they settle. Falls back to argus-opencv if PyGObject is missing.
    argus-opencv     the CSI camera through OpenCV's GStreamer backend (BGR frames)
    v4l2:<device>    a USB webcam on the Jetson, e.g. v4l2:auto or v4l2:/dev/video0
                     (the lab's 1080p MJPEG webcam via usb_camera.open_camera: lets you test
                     the Jetson -> PC path before the IMX219 works)
    file:<path>      a recorded video, stamped at camera.fps (offline testing, any OS)

Every source returns Frame(image, stamp_ns, wait_ns, index, pts_age_ns): stamp_ns is
time.monotonic_ns() when the frame was delivered (the PC converts it to its own clock).
"""

from collections import namedtuple
from pathlib import Path
import threading
import time

import numpy as np
import yaml

# ---------------------------------------------------------------------------------------
# Camera settings: change these here (or for one run: -p camera.exposure_us=2000).
# They are fixed on purpose, so the puck looks the same in every frame and the
# calibration stays valid. Changing the size or SENSOR_MODE needs a new lens calibration.
SENSOR_ID = 0          # CSI connector; try 1 if check_camera_imx219 finds no camera
WIDTH, HEIGHT, FPS = 1280, 720, 60
SENSOR_MODE = -1       # -1 = Argus picks the mode for WIDTH x HEIGHT at FPS
FLIP_METHOD = 0        # 0 none, 2 rotate 180 (camera upside down), 4 flip horizontal, 6 vertical
EXPOSURE_US = 3000     # fixed exposure. Blur = speed x exposure: 3 m/s x 3 ms = 9 mm.
                       #   Image too dark -> raise GAIN_MAX or the exposure (max ~16000 at 60 fps).
                       #   0 = full auto exposure (longer, blurrier; not for tracking)
GAIN_MIN, GAIN_MAX = 1.0, 10.625  # analog gain range auto exposure may use (IMX219: 1-10.625);
                                  #   equal values = fixed gain
WB_MODE = 1            # white balance: 1 auto (then locked), 5 daylight, 3 fluorescent, 0 off
LOCK_AFTER_S = 2.0     # lock the gain and white balance this long after start, so the puck's
                       #   colour stays put (0 = never lock)
TNR_MODE = 0           # temporal noise reduction OFF: it leaves ghost trails behind the puck
EE_MODE = 0            # edge enhancement OFF: it adds halos the colour mask can pick up
# ---------------------------------------------------------------------------------------

CAMERA_DEFAULTS = {
    'camera.source': 'argus',      # argus | argus-opencv | v4l2:<device> | file:<video>
    'camera.sensor_id': SENSOR_ID,
    'camera.sensor_mode': SENSOR_MODE,
    'camera.width': WIDTH,
    'camera.height': HEIGHT,
    'camera.fps': FPS,
    'camera.flip_method': FLIP_METHOD,
    'camera.exposure_us': EXPOSURE_US,
    'camera.gain_min': GAIN_MIN,
    'camera.gain_max': GAIN_MAX,
    'camera.isp_digital_gain': 1.0,
    'camera.wb_mode': WB_MODE,
    'camera.lock_after_s': LOCK_AFTER_S,
    'camera.saturation': 1.0,
    'camera.tnr_mode': TNR_MODE,
    'camera.ee_mode': EE_MODE,
    'camera.aeantibanding': 0,     # 0 off (only matters for auto exposure)
}

Frame = namedtuple('Frame', 'image stamp_ns wait_ns index pts_age_ns')


# ---------------------------------------------------------------- ROS-style parameter files

def _flatten(tree, prefix=''):
    flat = {}
    for key, value in tree.items():
        name = f'{prefix}{key}'
        if isinstance(value, dict):
            flat.update(_flatten(value, name + '.'))
        else:
            flat[name] = value
    return flat


def load_params(paths, node_name):
    """ROS 2 parameter YAML files -> {dotted.name: value} for ``node_name``, like
    ``--params-file``: each file's ``/**`` section, then the node's own section; later
    files override earlier ones. So the Jetson reads the same table.yaml as the PC."""
    params = {}
    for path in paths:
        if not path:
            continue
        data = yaml.safe_load(Path(path).expanduser().read_text(encoding='utf-8')) or {}
        for key in ('/**', node_name, '/' + node_name):
            section = data.get(key)
            if isinstance(section, dict):
                params.update(_flatten(section.get('ros__parameters') or {}))
    return params


def parse_overrides(items):
    """['camera.fps=30', 'hsv_low=[40,90,40]'] -> {'camera.fps': 30, 'hsv_low': [40, 90, 40]}."""
    result = {}
    for item in items or []:
        name, sep, value = item.partition('=')
        if not sep or not name.strip():
            raise ValueError(f'expected name=value, got {item!r}')
        result[name.strip()] = yaml.safe_load(value)
    return result


# ---------------------------------------------------------------- pipelines

def argus_pipeline(p, bgr=False):
    """GStreamer description for the CSI camera with the camera.* settings in ``p``."""
    p = {**CAMERA_DEFAULTS, **p}
    w, h, fps = int(p['camera.width']), int(p['camera.height']), int(p['camera.fps'])
    src = [f'nvarguscamerasrc name=src sensor-id={int(p["camera.sensor_id"])}',
           f'wbmode={int(p["camera.wb_mode"])}', f'tnr-mode={int(p["camera.tnr_mode"])}',
           f'ee-mode={int(p["camera.ee_mode"])}', f'saturation={float(p["camera.saturation"])}',
           f'aeantibanding={int(p["camera.aeantibanding"])}']
    if int(p['camera.sensor_mode']) >= 0:
        src.append(f'sensor-mode={int(p["camera.sensor_mode"])}')
    if float(p['camera.exposure_us']) > 0:
        ns = int(float(p['camera.exposure_us']) * 1000)
        if ns * fps > 1e9:
            raise ValueError(f'exposure {ns / 1e6:.1f} ms is longer than a frame at {fps} fps')
        src.append(f'exposuretimerange="{ns} {ns}"')
    g0, g1 = float(p['camera.gain_min']), float(p['camera.gain_max'])
    if not 1 <= g0 <= g1:
        raise ValueError('camera.gain_min/max must satisfy 1 <= min <= max')
    src.append(f'gainrange="{g0:g} {g1:g}"')
    d = float(p['camera.isp_digital_gain'])
    src.append(f'ispdigitalgainrange="{d:g} {d:g}"')
    tail = ('video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR' if bgr
            else f'video/x-raw,format=BGRx,width={w},height={h}')
    return (' '.join(src) +
            f' ! video/x-raw(memory:NVMM),width={w},height={h},framerate={fps}/1,format=NV12'
            f' ! nvvidconv flip-method={int(p["camera.flip_method"])} ! {tail}'
            ' ! appsink name=sink drop=true max-buffers=1 sync=false')


# ---------------------------------------------------------------- captures

class _LatestFrame:
    """Hand the newest frame from a producer thread to read(); older ones are dropped."""

    def __init__(self):
        self.cond = threading.Condition()
        self.latest = None
        self.produced = 0
        self.last_index = 0
        self.dropped = 0
        self.error = None

    def put(self, image, stamp_ns, pts_age_ns=None):
        with self.cond:
            self.produced += 1
            self.latest = Frame(image, stamp_ns, 0, self.produced, pts_age_ns)
            self.cond.notify_all()

    def fail(self, error):
        with self.cond:
            self.error = error
            self.cond.notify_all()

    def get(self, timeout_s):
        start = time.monotonic_ns()
        with self.cond:
            ready = self.cond.wait_for(lambda: self.error is not None or (
                self.latest is not None and self.latest.index > self.last_index), timeout_s)
            if self.error is not None:
                raise RuntimeError(self.error)
            if not ready:
                return None
            frame = self.latest
        if self.last_index:
            self.dropped += frame.index - self.last_index - 1
        self.last_index = frame.index
        return frame._replace(wait_ns=max(0, frame.stamp_ns - start))


class GstCapture:
    """nvarguscamerasrc through PyGObject. The appsink callback stamps each frame on
    arrival, so a frame that waits while the tracker is busy still gets its true delivery
    time, and the GStreamer clock gives the buffer's age since its PTS (diagnostics)."""

    def __init__(self, description, width, height, lock_after_s=0.0, log=print):
        import gi
        gi.require_version('Gst', '1.0')
        from gi.repository import Gst
        Gst.init(None)
        if Gst.ElementFactory.find('nvarguscamerasrc') is None:
            raise RuntimeError('GStreamer has no nvarguscamerasrc: this is not a Jetson with '
                               'the NVIDIA multimedia packages (nvidia-l4t-gstreamer)')
        self.Gst, self.size, self.log = Gst, (width, height), log
        self.description = description
        self.frames = _LatestFrame()
        self.pipeline = Gst.parse_launch(description)
        self.src = self.pipeline.get_by_name('src')
        sink = self.pipeline.get_by_name('sink')
        sink.set_property('emit-signals', True)
        sink.connect('new-sample', self._on_sample)
        self.lock_at = time.monotonic() + lock_after_s if lock_after_s > 0 else None
        if self.pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            self._raise_bus_error('could not start the camera pipeline')

    def _on_sample(self, sink):
        delivered = time.monotonic_ns()
        Gst = self.Gst
        sample = sink.emit('pull-sample')
        if sample is None:
            return Gst.FlowReturn.OK
        buf = sample.get_buffer()
        pts_age = None
        clock = self.pipeline.get_clock()
        if clock is not None and buf.pts != Gst.CLOCK_TIME_NONE:
            pts_age = clock.get_time() - self.pipeline.get_base_time() - buf.pts
        try:
            image = bgrx_array(buf.extract_dup(0, buf.get_size()), *self.size)
        except ValueError as error:
            self.frames.fail(str(error))
            return Gst.FlowReturn.ERROR
        self.frames.put(image, delivered, pts_age)
        return Gst.FlowReturn.OK

    def _raise_bus_error(self, default):
        msg = self.pipeline.get_bus().pop_filtered(self.Gst.MessageType.ERROR)
        if msg is not None:
            error, debug = msg.parse_error()
            raise RuntimeError(f'{error.message} ({debug}). If the camera is stuck: '
                               'sudo systemctl restart nvargus-daemon')
        raise RuntimeError(default)

    def read(self, timeout_s=2.0):
        frame = self.frames.get(timeout_s)
        if frame is None:
            self._raise_bus_error(f'no frame from the CSI camera in {timeout_s:g} s. Check the '
                                  'ribbon, camera.sensor_id, and sudo systemctl restart nvargus-daemon')
        if self.lock_at is not None and time.monotonic() >= self.lock_at:
            self.lock_at = None
            self.src.set_property('aelock', True)
            self.src.set_property('awblock', True)
            self.log('camera: auto exposure (gain) and white balance locked')
        return frame

    @property
    def dropped(self):
        return self.frames.dropped

    def release(self):
        Gst = self.Gst
        # EOS first: stopping nvarguscamerasrc abruptly can leave nvargus-daemon stuck.
        self.pipeline.send_event(Gst.Event.new_eos())
        self.pipeline.get_bus().timed_pop_filtered(Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
        self.pipeline.set_state(Gst.State.NULL)


def bgrx_array(data, width, height):
    """Raw BGRx bytes (rows may be padded) -> H x W x 4 uint8 array."""
    flat = np.frombuffer(data, np.uint8)
    if flat.size % height or flat.size // height < width * 4:
        raise ValueError(f'unexpected {flat.size}-byte frame for {width}x{height} BGRx')
    rows = flat.reshape(height, flat.size // height)
    if rows.shape[1] == width * 4:
        return rows.reshape(height, width, 4)
    return np.ascontiguousarray(rows[:, :width * 4]).reshape(height, width, 4)


class ThreadedCapture:
    """An OpenCV capture read in its own thread; read() returns the newest frame only."""

    def __init__(self, capture, description):
        self.capture, self.description = capture, description
        self.frames = _LatestFrame()
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        failures = 0
        while self.running:
            ok, image = self.capture.read()
            delivered = time.monotonic_ns()
            if not ok or image is None:
                failures += 1
                if failures >= 10:
                    self.frames.fail(f'{self.description} stopped delivering frames')
                    return
                time.sleep(0.01)
                continue
            failures = 0
            self.frames.put(image, delivered)

    def read(self, timeout_s=2.0):
        frame = self.frames.get(timeout_s)
        if frame is None:
            raise RuntimeError(f'no frame from {self.description} in {timeout_s:g} s')
        return frame

    @property
    def dropped(self):
        return self.frames.dropped

    def release(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.capture.release()


class FileCapture:
    """A recorded video, frame by frame, stamped as if captured at ``fps`` (so the filter
    sees the real frame spacing however fast the replay runs). ``realtime`` paces it."""

    def __init__(self, path, fps=FPS, realtime=False):
        import cv2
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise RuntimeError(f'cannot open the video {path}')
        file_fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.period_ns = int(1e9 / (file_fps if 1 <= file_fps <= 1000 else fps))
        self.description, self.realtime = f'file {path}', realtime
        self.start_ns = time.monotonic_ns()
        self.index = 0
        self.dropped = 0

    def read(self, timeout_s=2.0):
        ok, image = self.capture.read()
        if not ok or image is None:
            raise EOFError('end of the video')
        stamp = self.start_ns + self.index * self.period_ns
        if self.realtime:
            time.sleep(max(0.0, (stamp - time.monotonic_ns()) / 1e9))
        self.index += 1
        return Frame(image, stamp, 0, self.index, None)

    def release(self):
        self.capture.release()


def open_capture(p, log=print, realtime_files=False):
    """Open ``p['camera.source']`` with the camera.* settings in ``p``; returns an object
    with read() -> Frame, release(), .dropped and .description."""
    p = {**CAMERA_DEFAULTS, **p}
    source = str(p['camera.source']).strip()
    w, h, fps = int(p['camera.width']), int(p['camera.height']), int(p['camera.fps'])
    if source.startswith('file:'):
        return FileCapture(source[5:], fps, realtime_files)
    if source.startswith('v4l2:'):
        from vision.usb_camera import open_camera       # Linux only (fcntl)
        device = source[5:] or 'auto'
        return ThreadedCapture(open_camera(device, w, h, fps), f'USB webcam {device} {w}x{h}@{fps}')
    if source == 'argus':
        description = argus_pipeline(p)                 # bad settings raise here, not below
        try:
            capture = GstCapture(description, w, h, float(p['camera.lock_after_s']), log)
            capture.description = f'IMX219 sensor {p["camera.sensor_id"]} {w}x{h}@{fps} (GStreamer)'
            return capture
        except (ImportError, ValueError):        # no python3-gi, or no Gst typelib
            log('camera: PyGObject (python3-gi) not found, using OpenCV\'s GStreamer backend '
                '(BGR frames, slower, no AE/AWB lock). sudo apt install python3-gi gir1.2-gstreamer-1.0')
            source = 'argus-opencv'
    if source == 'argus-opencv':
        import cv2
        description = argus_pipeline(p, bgr=True)
        capture = cv2.VideoCapture(description, cv2.CAP_GSTREAMER)
        if not capture.isOpened():
            raise RuntimeError('OpenCV could not open the CSI camera. Check that '
                               '`python3 -c "import cv2; print(cv2.getBuildInformation())"` shows '
                               'GStreamer: YES (a pip opencv-python hides the system OpenCV), '
                               'and run check_camera_imx219 for details.')
        return ThreadedCapture(capture, f'IMX219 sensor {p["camera.sensor_id"]} {w}x{h}@{fps} (OpenCV)')
    raise ValueError(f'unknown camera.source {source!r}: argus, argus-opencv, v4l2:<dev>, file:<path>')
