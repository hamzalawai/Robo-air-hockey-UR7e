"""Keep the overhead webcam's pose up to date from the two table ArUco tags while tracking.

The tags are always in view, so the same measurement as calibrate_extrinsics.py can run
in the background: every call to ``add_frame`` detects both tags, and the pose is solved
from the median corners of the last ``window`` sightings. If the corners jump (the
webcam was bumped or re-aimed), the older sightings are dropped so the new pose is used
at once. A pose is only returned if its tag reprojection error is within the limit.
No ROS imports.
"""

from collections import deque
import math

import cv2
import numpy as np

from vision.aruco_layout import make_detector, ordered_corners, solve_pose
from vision.homography import CameraCalibration, plane_homography


def pose_from_pnp(rvec, tvec, object_points, puck_plane_z):
    """solvePnP's table -> camera (rvec, tvec) as camera_pose.yaml's camera-in-table pose."""
    rotation, _ = cv2.Rodrigues(rvec)
    translation = -rotation.T @ np.ravel(tvec)
    depths = (object_points @ rotation.T + np.ravel(tvec))[:, 2]
    if translation[2] <= max(float(object_points[:, 2].max()), puck_plane_z) or np.any(depths <= 0):
        raise ValueError('pose is inconsistent with an overhead camera')
    inverse = -np.ravel(rvec)
    angle = float(np.linalg.norm(inverse))
    quaternion = [0.0, 0.0, 0.0, 1.0]
    if angle > 0:
        quaternion = [*(inverse * (math.sin(angle / 2) / angle)).tolist(), math.cos(angle / 2)]
    return translation.tolist(), quaternion


class AutoCalibrator:
    def __init__(self, layout, calibration: CameraCalibration, window=5, jump_px=3.0,
                 max_error_px=2.0):
        if not (window >= 1 and jump_px > 0 and max_error_px > 0):
            raise ValueError('invalid auto calibration settings')
        self.layout, self.calibration = layout, calibration
        self.detect = make_detector(layout.dictionary)
        self.samples = deque(maxlen=int(window))
        self.jump_px, self.max_error_px = jump_px, max_error_px
        self.last_centers = None
        self.last_error = None   # why the last frame gave no new pose (for logging)

    def add_frame(self, bgr):
        """Return an updated CameraCalibration, or None (tags not both seen, bad fit)."""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detect(gray)
        found = ordered_corners(corners, ids, self.layout.ids)
        self.last_centers = None if found is None else found.reshape(2, 4, 2).mean(axis=1)
        if found is None:
            self.last_error = 'both tags not visible'
            return None
        if self.samples and np.mean(np.linalg.norm(found - self.samples[-1], axis=1)) > self.jump_px:
            self.samples.clear()                    # the webcam moved: start over from here
        self.samples.append(found)
        image_points = np.median(np.asarray(self.samples), axis=0)
        cal = self.calibration
        try:
            rvec, tvec, errors = solve_pose(self.layout.object_points, image_points,
                                            cal.matrix, cal.distortion)
            rms = float(np.sqrt(np.mean(errors ** 2)))
            if not rms <= self.max_error_px:
                raise ValueError(f'tag fit {rms:.2f} px > {self.max_error_px:.2f} px')
            plane_z = float(cal.pose['puck_plane_z'])
            translation, rotation = pose_from_pnp(rvec, tvec, self.layout.object_points, plane_z)
            homography = plane_homography(cal.matrix, translation, rotation, plane_z)
        except (cv2.error, RuntimeError, ValueError) as error:
            self.last_error = str(error)
            return None
        pose = dict(cal.pose, translation=translation, rotation_xyzw=rotation,
                    rms_reprojection_error_px=rms,
                    marker_centers_px=[image_points[:4].mean(axis=0).tolist(),
                                       image_points[4:].mean(axis=0).tolist()])
        self.calibration = CameraCalibration(cal.matrix, cal.distortion, cal.size, pose, homography)
        self.last_error = None
        return self.calibration

    def visible_tags_displaced(self):
        """Compare a current pair of visible tags with the last accepted pose."""
        previous = self.calibration.pose.get('marker_centers_px')
        if self.last_centers is None or previous is None:
            return False
        return np.linalg.norm(self.last_centers - previous, axis=1).max() > self.jump_px


def pose_change(a: CameraCalibration, b: CameraCalibration):
    """(translation change in m, rotation change in degrees) between two calibrations."""
    move = float(np.linalg.norm(np.subtract(a.pose['translation'], b.pose['translation'])))
    qa, qb = np.asarray(a.pose['rotation_xyzw']), np.asarray(b.pose['rotation_xyzw'])
    angle = 2 * math.degrees(math.acos(min(1.0, abs(float(qa @ qb)))))
    return move, angle
