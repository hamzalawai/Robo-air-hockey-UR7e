"""Find puck-coloured blobs that are at least loosely round (a fast puck is a blurred streak)."""

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    u: float
    v: float
    radius: float           # smallest enclosing circle (px), for drawing
    confidence: float       # fill * circularity, 0..1
    area_radius: float = 0.0  # radius of a disc with the blob's area (px): its size, even blurred


class PuckDetector:
    def __init__(self, hsv_low, hsv_high, min_radius_px=3.0, max_radius_px=60.0,
                 min_fill=0.52, min_circularity=0.55):
        low = np.asarray(hsv_low, dtype=int)
        high = np.asarray(hsv_high, dtype=int)
        if (low.shape != (3,) or high.shape != (3,) or
                np.any(low < 0) or np.any(high < 0) or
                np.any(low > [179, 255, 255]) or np.any(high > [179, 255, 255]) or
                np.any(low[1:] > high[1:]) or
                not 0 < min_radius_px < max_radius_px < math.inf or
                not 0 <= min_fill <= 1 or not 0 <= min_circularity <= 1):
            raise ValueError('invalid HSV limits, puck pixel radii or shape limits')
        low, high = low.astype(np.uint8), high.astype(np.uint8)
        self.ranges = [(low, high)]
        if low[0] > high[0]:
            # Red straddles both ends of OpenCV's hue scale.
            upper_red = np.array([179, high[1], high[2]], dtype=np.uint8)
            lower_red = np.array([0, low[1], low[2]], dtype=np.uint8)
            self.ranges = [(low, upper_red), (lower_red, high)]
        self.min_radius, self.max_radius = min_radius_px, max_radius_px
        self.min_fill, self.min_circularity = min_fill, min_circularity
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def candidates(self, bgr, rejected=None):
        """Blobs in the colour range that pass the shape limits, largest first. If ``rejected`` is a list, every
        other colour blob big enough to matter is appended to it as (u, v, radius, reason),
        for the debug image."""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        low, high = self.ranges[0]
        mask = cv2.inRange(hsv, low, high)
        for low, high in self.ranges[1:]:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, low, high))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        found = []
        min_area = math.pi * self.min_radius**2 * 0.5
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            (cu, cv), radius = cv2.minEnclosingCircle(contour)
            # Size by area, not the enclosing circle: a motion-blurred puck is a long
            # streak whose enclosing circle is far bigger than the puck.
            area_radius = math.sqrt(area / math.pi)
            if not self.min_radius <= area_radius <= self.max_radius:
                if rejected is not None:
                    rejected.append((cu, cv, radius, f'r={area_radius:.0f}px'))
                continue
            fill = area / (math.pi * radius**2)
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * math.pi * area / perimeter**2 if perimeter else 0.0
            if fill < self.min_fill or circularity < self.min_circularity:
                if rejected is not None:
                    rejected.append((cu, cv, radius, f'fill {fill:.2f} circ {circularity:.2f}'))
                continue
            moments = cv2.moments(contour)
            found.append(Detection(moments['m10'] / moments['m00'],
                                   moments['m01'] / moments['m00'],
                                   radius, min(1.0, fill * circularity), area_radius))
        return sorted(found, key=lambda detection: detection.area_radius, reverse=True)

    def detect(self, bgr):
        return next(iter(self.candidates(bgr)), None)
