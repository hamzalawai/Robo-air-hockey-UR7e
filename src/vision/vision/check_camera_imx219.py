#!/usr/bin/env python3
"""JETSON: check that the IMX219 streams 1280x720 at ~60 fps (no display or ROS needed).

    python3 src/vision/vision/check_camera_imx219.py
    python3 src/vision/vision/check_camera_imx219.py --sensor-id 1        # other CSI connector
    python3 src/vision/vision/check_camera_imx219.py --detect             # + puck detection
    python3 src/vision/vision/check_camera_imx219.py --source argus-opencv

Uses the settings of src/airhockey_bringup/config/camera_imx219.yaml (exposure, gain,
...), measures the frame rate, the largest gap between frames and how old each buffer is
when it arrives, and saves a frame (default ~/imx219_frame.jpg; copy it to the PC with
scp to look at it). With --detect it also runs the puck detector from vision_imx219.yaml
on every frame and prints the detection rate, the time it takes and the puck's HSV
values, for tuning hsv_low / hsv_high without a display.
"""

import argparse
from pathlib import Path
import sys
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from vision.camera_imx219 import CAMERA_DEFAULTS, load_params, open_capture, parse_overrides  # noqa: E402
from vision.puck_detector_imx219 import SCAN_SCALE, FastPuckDetector  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / 'src' / 'airhockey_bringup' / 'config'
NODE = 'jetson_tracker_imx219'


def list_video_devices():
    devices = sorted(Path('/sys/class/video4linux').glob('video*'))
    if not devices:
        print('Linux reports no /dev/video* devices. If the camera is plugged in: power off, '
              'reseat the ribbon (contacts the right way round), check `sudo dmesg | grep imx219` '
              'and that /opt/nvidia/jetson-io/jetson-io.py has an IMX219 overlay enabled.')
    for device in devices:
        try:
            print(f'Detected /dev/{device.name} ({(device / "name").read_text().strip()})')
        except OSError:
            pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--camera-config', default=str(CONFIG / 'camera_imx219.yaml'))
    parser.add_argument('--vision-config', default=str(CONFIG / 'vision_imx219.yaml'))
    parser.add_argument('--sensor-id', type=int)
    parser.add_argument('--source', help='argus | argus-opencv | v4l2:<device> | file:<video>')
    parser.add_argument('--seconds', type=float, default=3.0)
    parser.add_argument('--save', default=str(Path.home() / 'imx219_frame.jpg'))
    parser.add_argument('--detect', action='store_true')
    parser.add_argument('-p', '--param', action='append', default=[], metavar='NAME=VALUE')
    args = parser.parse_args(argv)

    p = {**CAMERA_DEFAULTS, **load_params([args.camera_config, args.vision_config], NODE)}
    if args.sensor_id is not None:
        p['camera.sensor_id'] = args.sensor_id
    if args.source:
        p['camera.source'] = args.source
    p.update(parse_overrides(args.param))
    width, height, fps = int(p['camera.width']), int(p['camera.height']), int(p['camera.fps'])
    detector = None
    if args.detect:
        detector = FastPuckDetector(p.get('hsv_low', [45, 100, 55]), p.get('hsv_high', [85, 255, 255]),
                                    p.get('min_radius_px', 3.0), p.get('max_radius_px', 60.0),
                                    p.get('min_fill', 0.25), p.get('min_circularity', 0.25),
                                    p.get('detector.scan_scale', SCAN_SCALE))
    list_video_devices()
    print(f'Testing {p["camera.source"]} sensor {p["camera.sensor_id"]} at {width}x{height}, '
          f'{fps} fps, exposure {p["camera.exposure_us"]} us ...', flush=True)
    try:
        capture = open_capture(p)
    except (RuntimeError, ValueError, OSError) as error:
        print(f'FAIL. {error}', file=sys.stderr)
        return 1
    try:
        print(f'Opened {capture.description}', flush=True)
        settle = time.monotonic() + 1.0                  # let auto exposure settle
        while time.monotonic() < settle:
            frame = capture.read()
        stamps, waits, ages, found, detect_ms, hsv = [], [], [], 0, [], []
        dropped_before = capture.dropped
        end = time.monotonic() + args.seconds
        while time.monotonic() < end:
            frame = capture.read()
            stamps.append(frame.stamp_ns)
            waits.append(frame.wait_ns / 1e6)
            if frame.pts_age_ns is not None:
                ages.append(frame.pts_age_ns / 1e6)
            if detector is not None:
                start = time.perf_counter()
                blobs = detector.scan(frame.image)
                detect_ms.append((time.perf_counter() - start) * 1e3)
                if blobs:
                    found += 1
                    if len(hsv) < 30:
                        b = blobs[0]
                        r = max(2, int(b.area_radius * 0.6))
                        patch = frame.image[max(0, int(b.v) - r):int(b.v) + r + 1,
                                            max(0, int(b.u) - r):int(b.u) + r + 1]
                        if patch.ndim == 3 and patch.shape[2] == 4:
                            patch = cv2.cvtColor(patch, cv2.COLOR_BGRA2BGR)
                        hsv.append(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3))
        image = frame.image
    except (RuntimeError, EOFError) as error:
        print(f'FAIL. {error}', file=sys.stderr)
        return 1
    finally:
        capture.release()

    shape = image.shape
    if (shape[1], shape[0]) != (width, height):
        print(f'FAIL. frames are {shape[1]}x{shape[0]}, expected {width}x{height}', file=sys.stderr)
        return 1
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if args.save and cv2.imwrite(str(Path(args.save).expanduser()), image):
        print(f'Saved a frame to {args.save}')
    gaps = np.diff(stamps) / 1e6 if len(stamps) > 1 else np.array([0.0])
    measured = (len(stamps) - 1) / ((stamps[-1] - stamps[0]) / 1e9) if len(stamps) > 1 else 0.0
    print(f'{measured:.1f} fps over {len(stamps)} frames; frame gap median {np.median(gaps):.1f} ms, '
          f'max {gaps.max():.1f} ms; {capture.dropped - dropped_before} frames dropped by the reader; '
          f'waited {np.mean(waits):.1f} ms per frame on average')
    if ages:
        print(f'Buffer age at delivery (since its GStreamer timestamp): median {np.median(ages):.1f} ms. '
              'If nvarguscamerasrc stamps buffers at capture this is the camera pipeline delay '
              '(-> prediction extra_latency); if it stamps on output it is near 0.')
    if detector is not None:
        print(f'Puck found in {found}/{len(stamps)} frames; full-frame search '
              f'{np.median(detect_ms):.2f} ms median, {max(detect_ms):.2f} ms max '
              '(the tracker searches a small window while tracking, much faster).')
        if hsv:
            values = np.concatenate(hsv)
            low, mid, high = np.percentile(values, [5, 50, 95], axis=0).astype(int)
            print(f'Puck HSV (OpenCV scale) 5% {low.tolist()}, median {mid.tolist()}, 95% {high.tolist()}')
    if measured < 0.9 * fps:
        print(f'FAIL. {measured:.1f} fps is below {fps}. A long exposure (camera.exposure_us) '
              'or a sensor mode without this rate lowers it; `sudo nvpmodel -m 0 && sudo jetson_clocks`.',
              file=sys.stderr)
        return 1
    print(f'PASS. {width}x{height} at {measured:.1f} fps.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
