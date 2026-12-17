#!/usr/bin/env python3
"""Check that the overhead USB webcam streams 1920x1080 MJPEG at ~30 fps (no display needed).

    ros2 run vision check_camera                        # auto-detects the webcam
    python3 src/vision/vision/check_camera.py /dev/video0
"""

import sys
import time
from pathlib import Path

import cv2

if __package__:
    from vision.usb_camera import DEVICE, FPS, HEIGHT, WIDTH, open_camera, resolve_device
else:  # run as a plain script from the source tree
    from usb_camera import DEVICE, FPS, HEIGHT, WIDTH, open_camera, resolve_device


SAMPLE_FRAMES = 2 * FPS
MIN_MEASURED_FPS = FPS - 2  # allow for scheduler jitter in the two-second sample


def list_video_devices():
    devices = sorted(Path('/sys/class/video4linux').glob('video*'),
                     key=lambda p: int(p.name[5:]) if p.name[5:].isdigit() else 0)
    if not devices:
        print('Linux reports no /dev/video* devices.')
    for device in devices:
        try:
            name = (device / 'name').read_text().strip()
        except OSError:
            continue
        print(f'Detected /dev/{device.name} ({name})')


def read_frame(camera, path):
    ok, frame = camera.read()
    if not ok or frame is None:
        raise RuntimeError(f'could not read a frame from {path}')
    if frame.shape != (HEIGHT, WIDTH, 3):
        raise RuntimeError(f'{path} delivered {frame.shape[1]}x{frame.shape[0]}, '
                           f'not {WIDTH}x{HEIGHT}')


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    path = resolve_device(argv[0] if argv else DEVICE)
    try:
        list_video_devices()
        print(f'Testing {path} at {WIDTH}x{HEIGHT} MJPG, {FPS} fps...', flush=True)
        camera = open_camera(path)
        try:
            for _ in range(5):                      # let auto exposure settle
                read_frame(camera, path)
            start = time.monotonic()
            for _ in range(SAMPLE_FRAMES):
                read_frame(camera, path)
            measured = SAMPLE_FRAMES / (time.monotonic() - start)
        finally:
            camera.release()
    except (cv2.error, OSError, RuntimeError) as error:
        print(f'Camera check failed: {error}', file=sys.stderr)
        return 1
    if measured < MIN_MEASURED_FPS:
        print(f'FAIL. {path} delivered only {measured:.1f} fps (dim light lowers the '
              'webcam frame rate; turn on the lights or set exposure manually).', file=sys.stderr)
        return 1
    print(f'PASS. {path} streamed {WIDTH}x{HEIGHT} at {measured:.1f} fps.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
