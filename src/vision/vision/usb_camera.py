"""Open the overhead USB webcam (Tewiky, 1920x1080 MJPEG at 30 fps) with V4L2.

Shared by puck_tracker_node, usb_camera_node, check_camera.py and the calibration
scripts so they all use the capture mode the intrinsics were measured in.
No ROS imports: the calibration scripts run with plain Python.

Device: ``auto`` (default) picks the webcam by its stable /dev/v4l/by-id name, so it
is not confused with the wrist RealSense, whose /dev/video numbers move around when
either camera is re-plugged: first our Tewiky ("USB_CAMERA"), else any other USB webcam
that is not a RealSense. A number (``0``) or a path (``/dev/video0``) also works.
Another webcam model may not do 1920x1080 MJPEG; see docs/usb-camera-setup.md.
"""

import fcntl
import os
from pathlib import Path
import struct

import cv2

DEVICE = 'auto'
WIDTH, HEIGHT, FPS = 1920, 1080, 30
# The webcam reports itself as "USB CAMERA"; the RealSense as "Intel(R) RealSense...".
BY_ID_PATTERN = '*USB_CAMERA*-video-index0'


def resolve_device(device=DEVICE) -> str:
    """'auto' | 0 | '0' | '/dev/video0' | by-id path -> a device path for OpenCV."""
    device = str(device).strip()
    if device in ('', 'auto'):
        by_id = Path('/dev/v4l/by-id')
        found = sorted(by_id.glob(BY_ID_PATTERN)) or sorted(
            p for p in by_id.glob('*-video-index0') if 'realsense' not in p.name.lower())
        return str(found[0]) if found else '/dev/video0'
    if device.isdigit():
        return f'/dev/video{device}'
    return device


# V4L2 control ids (linux/v4l2-controls.h) and ioctls on struct v4l2_control {u32 id; s32 value}.
CONTROL_IDS = {
    'white_balance_automatic': 0x0098090c,
    'white_balance_temperature': 0x0098091a,
    'gain': 0x00980913,
    'power_line_frequency': 0x00980918,     # 0 off, 1 = 50 Hz, 2 = 60 Hz (US)
    'auto_exposure': 0x009a0901,            # 1 = manual, 3 = auto (aperture priority)
    'exposure_time_absolute': 0x009a0902,   # units of 100 us
}
VIDIOC_G_CTRL, VIDIOC_S_CTRL = 0xC008561B, 0xC008561C


def set_controls(device, controls):
    """Set V4L2 controls (name -> value, in this order) on the webcam; works while it
    streams. Returns {name: value read back}, or {name: 'error text'} for a control this
    webcam does not have or refused. Settings last until the webcam is unplugged."""
    result = {}
    fd = os.open(resolve_device(device), os.O_RDWR)
    try:
        for name, value in controls.items():
            try:
                fcntl.ioctl(fd, VIDIOC_S_CTRL, struct.pack('Ii', CONTROL_IDS[name], int(value)))
                read = fcntl.ioctl(fd, VIDIOC_G_CTRL, struct.pack('Ii', CONTROL_IDS[name], 0))
                result[name] = struct.unpack('Ii', read)[1]
            except (KeyError, OSError) as error:
                result[name] = f'not set ({error})'
    finally:
        os.close(fd)
    return result


def open_camera(device=DEVICE, width=WIDTH, height=HEIGHT, fps=FPS):
    """Open the webcam in MJPEG at width x height and fps, or raise RuntimeError.

    MJPEG is required: the camera only reaches 1080p at 30 fps in MJPEG (its raw YUYV
    mode is a few fps at 1080p). A driver fallback to another size or codec would
    invalidate the calibration, so it is rejected instead of silently accepted.
    """
    path = resolve_device(device)
    capture = cv2.VideoCapture(path, cv2.CAP_V4L2)
    try:
        if not capture.isOpened():
            raise RuntimeError(f'cannot open {path}. Is the USB webcam plugged in, and is no '
                               'other program (e.g. usb_camera_node, the tracker) using it?')
        mjpg = cv2.VideoWriter_fourcc(*'MJPG')
        capture.set(cv2.CAP_PROP_FOURCC, mjpg)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        capture.set(cv2.CAP_PROP_FPS, fps)
        # Do NOT set CAP_PROP_BUFFERSIZE=1: with this webcam's V4L2 driver it halves the
        # rate to ~15 fps (measured on the lab PC: 14.9 vs 29.7 fps).

        size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        codec = int(capture.get(cv2.CAP_PROP_FOURCC))
        if size != (width, height) or codec != mjpg:
            fourcc = codec.to_bytes(4, 'little', signed=codec < 0).decode('ascii', 'replace')
            raise RuntimeError(f'{path} gave {size[0]}x{size[1]} {fourcc!r}, expected '
                               f'{width}x{height} MJPG. Check v4l2-ctl -d {path} --list-formats-ext')
        return capture
    except Exception:
        capture.release()
        raise
