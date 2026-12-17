"""The two table ArUco tags: their measured layout and how to detect them.

One file, ``marker_layout.yaml``, says where the two tags sit in the TABLE frame
(origin = playing-surface center, +x toward the opposing goal, +z up). Both cameras use it:

* the overhead USB webcam  -> calibration/calibrate_extrinsics.py -> table -> overhead_camera
* the wrist RealSense      -> table_to_base_aruco                 -> base_link -> table

so the webcam's pose in base_link follows for any webcam placement and any robot.
No ROS imports: the calibration scripts use this with plain Python.

Layout YAML (meters / degrees)::

    dictionary: DICT_4X4_50          # optional, this is the default
    marker_side_m: 0.05              # outer black border
    rail_height_m: 0.02              # tag surface above the playing surface
    puck_thickness_m: 0.005
    markers:
      - {id: 0, center_xy_m: [x, y], rotation_deg: 0}
      - {id: 1, center_xy_m: [x, y], rotation_deg: 0}

rotation_deg is counterclockwise from a print with its right toward table +X and its
top toward table +Y.
"""

import math
from pathlib import Path

import cv2
import numpy as np
import yaml

DEFAULT_DICTIONARY = 'DICT_4X4_50'


def marker_object_points(side, centers, angles_deg, rail_height):
    """8 x 3 corners (tag 0 then tag 1) in the table frame, in ArUco's corner order."""
    centers = np.asarray(centers, dtype=float)
    angles = np.asarray(angles_deg, dtype=float)
    if (centers.shape != (2, 2) or not np.isfinite(centers).all() or
            angles.shape != (2,) or not np.isfinite(angles).all() or
            not 0 < side < math.inf or not 0 <= rail_height < math.inf or
            np.linalg.norm(centers[0] - centers[1]) < side):
        raise ValueError('Set two distinct measured marker centers, angles, side and rail height.')

    half = side / 2
    # ArUco reports corners in decoded marker order, starting at top left.
    square = np.array([[-half, half], [half, half], [half, -half], [-half, -half]])
    corners = []
    for center, angle_deg in zip(centers, angles):
        angle = math.radians(angle_deg)
        cos_angle, sin_angle = math.cos(angle), math.sin(angle)
        rotation = np.array([[cos_angle, -sin_angle], [sin_angle, cos_angle]])
        corners.extend(square @ rotation.T + center)
    return np.column_stack((corners, np.full(8, rail_height)))


class Layout:
    """Parsed marker_layout.yaml."""

    def __init__(self, data, source='marker layout'):
        if not isinstance(data, dict):
            raise ValueError(f'{source} must be a YAML mapping')
        missing = [k for k in ('marker_side_m', 'rail_height_m', 'puck_thickness_m')
                   if data.get(k) is None]
        markers = data.get('markers') or []
        if len(markers) != 2:
            raise ValueError(f'{source}: list exactly two markers')
        for i, m in enumerate(markers):
            if type(m.get('id')) is not int:
                missing.append(f'markers[{i}].id')
            if m.get('rotation_deg') is None:
                missing.append(f'markers[{i}].rotation_deg')
            c = m.get('center_xy_m') or [None, None]
            if len(c) != 2 or None in c:
                missing.append(f'markers[{i}].center_xy_m')
        if missing:
            raise ValueError(f'{source}: measure and fill in {", ".join(missing)}')
        self.dictionary = data.get('dictionary', DEFAULT_DICTIONARY)
        self.side = float(data['marker_side_m'])
        self.rail_height = float(data['rail_height_m'])
        self.puck_thickness = float(data['puck_thickness_m'])
        if not 0 < self.puck_thickness < math.inf:
            raise ValueError(f'{source}: puck_thickness_m must be positive')
        self.ids = tuple(m['id'] for m in markers)
        if self.ids[0] == self.ids[1]:
            raise ValueError(f'{source}: the two markers need different IDs')
        self.object_points = marker_object_points(
            self.side, [m['center_xy_m'] for m in markers],
            [m['rotation_deg'] for m in markers], self.rail_height)

    @classmethod
    def load(cls, path):
        path = Path(path).expanduser()
        return cls(yaml.safe_load(path.read_text(encoding='utf-8')), str(path))


def make_detector(dictionary_name=DEFAULT_DICTIONARY):
    """Return detect(gray) -> (corners, ids, rejected) for OpenCV 4.5 (lab) and 4.7+."""
    if not hasattr(cv2, 'aruco'):
        raise RuntimeError('The installed OpenCV build must include the ArUco module.')
    aruco = cv2.aruco
    dictionary_id = getattr(aruco, dictionary_name, None)
    if dictionary_id is None:
        raise ValueError(f'Unknown ArUco dictionary {dictionary_name!r}.')
    dictionary = aruco.getPredefinedDictionary(dictionary_id)
    if hasattr(aruco, 'ArucoDetector'):
        parameters = aruco.DetectorParameters()
        parameters.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        return aruco.ArucoDetector(dictionary, parameters).detectMarkers
    parameters = aruco.DetectorParameters_create()   # OpenCV < 4.7 (the lab's 4.5.4)
    parameters.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX

    def detect(gray):
        return aruco.detectMarkers(gray, dictionary, parameters=parameters)
    return detect


def ordered_corners(corners, ids, marker_ids):
    """8 x 2 pixel corners in layout order, or None unless each tag is seen exactly once."""
    if ids is None:
        return None
    seen = ids.ravel().tolist()
    if not all(seen.count(m) == 1 for m in marker_ids):
        return None
    return np.concatenate([corners[seen.index(m)].reshape(4, 2) for m in marker_ids])


def solve_pose(object_points, image_points, matrix, distortion):
    """Table -> camera (rvec, tvec) from the 8 corners, plus per-corner pixel errors."""
    image_points = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    ok, rvec, tvec = cv2.solvePnP(object_points, image_points, matrix, distortion,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
        raise RuntimeError('solvePnP could not estimate a finite pose.')
    rvec, tvec = cv2.solvePnPRefineLM(object_points, image_points, matrix, distortion, rvec, tvec)
    projected, _ = cv2.projectPoints(object_points, rvec, tvec, matrix, distortion)
    errors = np.linalg.norm(projected.reshape(-1, 2) - image_points, axis=1)
    return rvec, tvec, errors
