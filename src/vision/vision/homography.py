"""Projection between undistorted image pixels and a horizontal puck plane."""

from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np
import yaml


def quaternion_rotation(xyzw):
    q = np.asarray(xyzw, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or not np.isclose(np.linalg.norm(q), 1):
        raise ValueError('rotation_xyzw must be a unit quaternion')
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])


def plane_homography(matrix, translation, rotation_xyzw, plane_z):
    """Map undistorted pixels to table XY using the camera pose in table coordinates."""
    rotation = quaternion_rotation(rotation_xyzw).T
    camera = np.asarray(translation, dtype=float)
    if (camera.shape != (3,) or not np.isfinite(camera).all() or
            not math.isfinite(plane_z) or camera[2] <= plane_z):
        raise ValueError('camera must be above the puck plane')
    translation_optical = rotation @ (np.array([0.0, 0.0, plane_z]) - camera)
    if translation_optical[2] <= 0:
        raise ValueError('the playing-surface center is behind the optical camera')
    return np.linalg.inv(matrix @ np.column_stack((rotation[:, :2], translation_optical)))


def pixel_to_table(homography, u, v):
    x, y, w = homography @ (u, v, 1.0)
    if not math.isfinite(w) or abs(w) < 1e-12:
        raise ValueError('pixel ray does not intersect the puck plane')
    return float(x / w), float(y / w)


@dataclass(frozen=True)
class CameraCalibration:
    matrix: np.ndarray
    distortion: np.ndarray
    size: tuple[int, int]
    pose: dict
    homography: np.ndarray

    @classmethod
    def load(cls, intrinsics_path, pose_path, max_error_px=2.0):
        storage = cv2.FileStorage(str(Path(intrinsics_path).expanduser()), cv2.FILE_STORAGE_READ)
        try:
            if not storage.isOpened():
                raise ValueError(f'could not read camera intrinsics at {intrinsics_path}')
            matrix = storage.getNode('camera_matrix').mat()
            distortion = storage.getNode('distortion_coefficients').mat()
            size = (int(storage.getNode('image_width').real()),
                    int(storage.getNode('image_height').real()))
        finally:
            storage.release()
        if (matrix is None or matrix.shape != (3, 3) or not np.isfinite(matrix).all() or
                matrix[0, 0] <= 0 or matrix[1, 1] <= 0 or
                distortion is None or not np.isfinite(distortion).all() or min(size) <= 0):
            raise ValueError('invalid camera intrinsics')

        pose = yaml.safe_load(Path(pose_path).expanduser().read_text(encoding='utf-8'))
        if (not isinstance(pose, dict) or pose.get('parent_frame') != 'table' or
                pose.get('convention') != 'playing_surface_center'):
            raise ValueError('calibrate the camera using the playing-surface center as the table origin')
        error = float(pose['rms_reprojection_error_px'])
        if not math.isfinite(error) or not 0 <= error <= max_error_px:
            raise ValueError(f'camera pose reprojection error {error:.2f} px exceeds {max_error_px:.2f} px')
        if tuple(pose['image_size']) != size:
            raise ValueError('the intrinsics and camera pose use different capture sizes')
        h = plane_homography(matrix, pose['translation'], pose['rotation_xyzw'],
                             float(pose['puck_plane_z']))
        return cls(matrix, distortion, size, pose, h)

    def project(self, table_points):
        """Table-frame (x, y, z) points -> distorted image pixels (N x 2), for drawing."""
        rotation = quaternion_rotation(self.pose['rotation_xyzw'])    # camera in table
        translation = np.asarray(self.pose['translation'], dtype=float)
        rvec, _ = cv2.Rodrigues(rotation.T)                           # table -> camera
        tvec = -rotation.T @ translation
        pixels, _ = cv2.projectPoints(np.asarray(table_points, dtype=float).reshape(-1, 1, 3),
                                      rvec, tvec, self.matrix, self.distortion)
        return pixels.reshape(-1, 2)

    def measurements(self, u, v, radius_px):
        """Return puck center and average of two projected pixel radii in meters."""
        points = np.array([[[u, v]], [[u + radius_px, v]], [[u, v + radius_px]]], dtype=np.float64)
        points = cv2.undistortPoints(points, self.matrix, self.distortion, P=self.matrix)
        center, right, down = (pixel_to_table(self.homography, *p[0]) for p in points)
        radius = (math.dist(center, right) + math.dist(center, down)) / 2
        return center[0], center[1], radius
