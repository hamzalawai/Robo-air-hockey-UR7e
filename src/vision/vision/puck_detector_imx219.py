"""Fast puck detection for the IMX219 tracker: search a small window, not the whole frame.

Same colour and shape test as puck_detector.py (FastPuckDetector subclasses PuckDetector
and keeps its parameters), with three speed-ups for 60 fps on the Jetson's CPU:

* Frames may be BGRx (4 channels, straight from the Jetson's hardware converter). Only
  the pixels that are searched get converted to BGR and HSV.
* While the puck is tracked, only a window around its last sighting is searched. The
  window is sized from the puck's own size in pixels there (so it adapts to the wide
  lens and perspective) and the fastest plausible puck speed, in every direction, so a
  hit puck stays inside it too. The SEARCH_* constants below set its size.
* When the window has no puck, or a blob touches the window's edge, the whole frame is
  scanned at reduced resolution (``scan_scale``, 0.5 = a quarter of the pixels) and each
  blob found is re-measured at full resolution with the real limits.

``measure()`` maps a blob to the table like CameraCalibration.measurements, but runs the
undistortion until it converges: OpenCV's default (5 fixed iterations) leaves errors of
millimetres to centimetres near the edges of a strongly distorting wide-angle lens.

No ROS imports.
"""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from vision.homography import pixel_to_table
from vision.puck_detector import Detection, PuckDetector

# ---------------------------------------------------------------------------------------
# Search tuning: change these here. They are deliberately generous: a bigger window costs
# a little time per frame, a too-small one makes the tracker fall back to full scans.
# Whatever the window misses, the whole frame is scanned in the same frame, so a puck
# is never lost because of the window; it only gets slower.
SEARCH_WINDOW = True        # False = scan the whole frame every frame (simplest, slowest)
SEARCH_MAX_SPEED = 10.0     # m/s: the window holds a puck moving up to this fast in any
                            #   direction (hard hits are ~3-6 m/s)
SEARCH_MARGIN_PX = 40.0     # extra pixels on every side
SEARCH_MIN_HALF_PX = 100.0  # window is at least 2 x this (200 x 200 px at 1280 x 720)
SEARCH_MAX_FRACTION = 0.5   # half-size above this x the image's long side -> full scan instead
SCAN_SCALE = 0.5            # full scans run at this scale (0.5 = a quarter of the pixels),
                            #   then each blob is re-measured at full size. 1.0 = full size.
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Track:
    """The last sighting the filter used: centre and size (area radius) in pixels, time (s)."""
    u: float
    v: float
    radius_px: float
    stamp: float


def search_window(track, stamp, image_size, puck_radius_m, max_speed=SEARCH_MAX_SPEED,
                  margin_px=SEARCH_MARGIN_PX, min_half_px=SEARCH_MIN_HALF_PX,
                  max_half_fraction=SEARCH_MAX_FRACTION):
    """(x0, y0, x1, y1) pixel window that holds the puck at ``stamp`` if it moved at most
    ``max_speed`` m/s in any direction since ``track``; None if that window would be so
    big that a full scan is just as cheap. The local scale (px per m) is the puck's own
    pixel radius over its real radius."""
    dt = max(0.0, stamp - track.stamp)
    r = max(track.radius_px, 2.0)
    half = max(r * (2.0 + max_speed * dt / puck_radius_m) + margin_px, min_half_px)
    w, h = image_size
    if half > max_half_fraction * max(w, h):
        return None
    x0, x1 = max(0, math.floor(track.u - half)), min(w, math.ceil(track.u + half) + 1)
    y0, y1 = max(0, math.floor(track.v - half)), min(h, math.ceil(track.v + half) + 1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return x0, y0, x1, y1


def touches_edge(detection, window, image_size, tolerance=1.0):
    """True if a blob reaches a side of the window that is not the image border (it may
    continue outside the window, so its centre and size are not trustworthy)."""
    x0, y0, x1, y1 = window
    w, h = image_size
    d = detection
    return ((x0 > 0 and d.u - d.radius <= x0 + tolerance) or
            (y0 > 0 and d.v - d.radius <= y0 + tolerance) or
            (x1 < w and d.u + d.radius >= x1 - 1 - tolerance) or
            (y1 < h and d.v + d.radius >= y1 - 1 - tolerance))


def _to_bgr(image):
    return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR) if image.ndim == 3 and image.shape[2] == 4 else image


class FastPuckDetector(PuckDetector):
    def __init__(self, hsv_low, hsv_high, min_radius_px=3.0, max_radius_px=60.0,
                 min_fill=0.52, min_circularity=0.55, scan_scale=SCAN_SCALE, max_refine=6):
        super().__init__(hsv_low, hsv_high, min_radius_px, max_radius_px, min_fill, min_circularity)
        if not 0 < scan_scale <= 1 or max_refine < 1:
            raise ValueError('scan_scale must be in (0, 1] and max_refine >= 1')
        self.scan_scale, self.max_refine = float(scan_scale), int(max_refine)
        self.coarse = None
        if scan_scale < 1:
            # Loose limits at reduced resolution (small blobs look ragged there); every
            # blob found is re-measured at full resolution with the real limits.
            s = scan_scale
            self.coarse = PuckDetector(hsv_low, hsv_high, max(0.75, 0.8 * min_radius_px * s),
                                       1.5 * max_radius_px * s, 0.6 * min_fill, 0.6 * min_circularity)

    def _run(self, detector, image, rejected, x0=0, y0=0, scale_x=1.0, scale_y=1.0):
        local = [] if rejected is not None else None
        found = PuckDetector.candidates(detector, _to_bgr(image), local)
        # pixel centres: a pixel i at scale s covers full-resolution [i/s, (i+1)/s)
        fx = (lambda u: (u + 0.5) / scale_x - 0.5) if scale_x != 1 else (lambda u: u)
        fy = (lambda v: (v + 0.5) / scale_y - 0.5) if scale_y != 1 else (lambda v: v)
        k = 1.0 / min(scale_x, scale_y)
        if rejected is not None:
            rejected.extend((x0 + fx(u), y0 + fy(v), r * k, reason) for u, v, r, reason in local)
        return [Detection(x0 + fx(d.u), y0 + fy(d.v), d.radius * k, d.confidence, d.area_radius * k)
                for d in found]

    def candidates_in(self, frame, window=None, rejected=None):
        """Blobs (full-resolution pixels) inside ``window`` = (x0, y0, x1, y1), or the whole
        frame at full resolution if None; largest first, like PuckDetector.candidates."""
        if window is None:
            return self._run(self, frame, rejected)
        x0, y0, x1, y1 = window
        return self._run(self, frame[y0:y1, x0:x1], rejected, x0, y0)

    def scan(self, frame, rejected=None):
        """The whole frame: at scan_scale, then each blob re-measured at full resolution."""
        if self.coarse is None:
            return self.candidates_in(frame, None, rejected)
        h, w = frame.shape[:2]
        size = (max(1, round(w * self.scan_scale)), max(1, round(h * self.scan_scale)))
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        coarse = self._run(self.coarse, small, None, 0, 0, size[0] / w, size[1] / h)
        refined = []
        for blob in coarse[:self.max_refine]:
            pad = blob.radius + 3.0 / self.scan_scale + 4.0
            for _ in range(2):                    # grow the window once if the blob reaches its edge
                window = (max(0, math.floor(blob.u - pad)), max(0, math.floor(blob.v - pad)),
                          min(w, math.ceil(blob.u + pad) + 1), min(h, math.ceil(blob.v + pad) + 1))
                found = self.candidates_in(frame, window, None)
                if not any(touches_edge(d, window, (w, h)) for d in found):
                    break
                pad *= 2
            if not found:                         # failed the full-resolution test
                if rejected is not None:
                    self.candidates_in(frame, window, rejected)
                continue
            best = min(found, key=lambda d: (d.u - blob.u) ** 2 + (d.v - blob.v) ** 2)
            if all((best.u - d.u) ** 2 + (best.v - d.v) ** 2 > 1.0 for d in refined):
                refined.append(best)
        if rejected is not None and len(coarse) > self.max_refine:
            rejected.extend((d.u, d.v, d.radius, 'not checked') for d in coarse[self.max_refine:])
        return sorted(refined, key=lambda d: d.area_radius, reverse=True)


# ---------------------------------------------------------------- pixels -> table

_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-6)


def undistort_pixels(calibration, pixels):
    """Distorted pixels -> undistorted pixels (same camera matrix), iterated to convergence."""
    points = np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2)
    matrix, distortion = calibration.matrix, calibration.distortion
    if hasattr(cv2, 'undistortPointsIter'):                         # OpenCV 4.x
        out = cv2.undistortPointsIter(points, matrix, distortion, None, matrix, _CRITERIA)
    else:                                                           # OpenCV 5: criteria argument
        out = cv2.undistortPoints(points, matrix, distortion, R=None, P=matrix, criteria=_CRITERIA)
    return out.reshape(-1, 2)


def measure(calibration, u, v, radius_px):
    """Puck centre (x, y) on the table and its radius (m), from its pixel centre and pixel
    radius. Raises ValueError if a pixel ray misses the puck plane."""
    center, right, down = (pixel_to_table(calibration.homography, *p) for p in undistort_pixels(
        calibration, [(u, v), (u + radius_px, v), (u, v + radius_px)]))
    radius = (math.dist(center, right) + math.dist(center, down)) / 2
    return center[0], center[1], radius
