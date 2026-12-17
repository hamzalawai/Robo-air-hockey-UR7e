import numpy as np
import pytest

from vision.homography import pixel_to_table, plane_homography, quaternion_rotation
from vision.table_to_base_calibrator import fit_transform, rotation_quaternion


def test_overhead_geometry_resolves_table_center_and_puck_height():
    k = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]])
    homography = plane_homography(k, (0, 0, 1), (1, 0, 0, 0), 0.02)
    assert pixel_to_table(homography, 640, 360) == pytest.approx((0, 0))
    assert pixel_to_table(homography, 704, 424) == pytest.approx((0.098, -0.098))
    with pytest.raises(ValueError, match='behind'):
        plane_homography(k, (0, 0, 1), (0, 0, 0, 1), 0.02)


def test_table_registration_maps_measured_points_into_robot_base():
    table = np.array([[-0.24, -0.11, 0], [-0.24, 0.10, 0], [0.25, 0.0, 0], [0.0, 0.11, 0]])
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    translation = np.array([0.4, 0.5, -0.06])
    t, r, errors = fit_transform(table, table @ rotation.T + translation)
    np.testing.assert_allclose(t, translation, atol=1e-12)
    np.testing.assert_allclose(quaternion_rotation(rotation_quaternion(r)), rotation, atol=1e-12)
    assert errors.max() < 1e-12
    with pytest.raises(ValueError, match='two directions'):
        fit_transform([(0, 0, 0), (1, 0, 0), (2, 0, 0)], [(0, 0, 0), (0, 1, 0), (0, 2, 0)])
