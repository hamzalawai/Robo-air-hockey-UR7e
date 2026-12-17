"""End to end on a rendered image: draw the two tags as a camera at a known pose sees them,
detect them, solve, and recover base_link -> table (no ROS graph needed)."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

pytest.importorskip('rclpy')

from vision.aruco_layout import Layout, make_detector, ordered_corners  # noqa: E402
from vision.homography import quaternion_rotation  # noqa: E402
from vision.table_to_base_aruco import solve, to_matrix  # noqa: E402

LAYOUT = {
    'marker_side_m': 0.05, 'rail_height_m': 0.02, 'puck_thickness_m': 0.005,
    'markers': [{'id': 0, 'center_xy_m': [-0.30, 0.17], 'rotation_deg': 0},
                {'id': 1, 'center_xy_m': [0.30, -0.17], 'rotation_deg': 90}],
}
K = np.array([[1380.0, 0, 960], [0, 1380.0, 540], [0, 0, 1]])
SIZE = (1920, 1080)


def marker_image(marker_id, pixels=400):
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    if hasattr(aruco, 'generateImageMarker'):
        return aruco.generateImageMarker(dictionary, marker_id, pixels)
    return aruco.drawMarker(dictionary, marker_id, pixels)


def look_at(eye, target):
    """table -> camera (4x4) for an optical camera at eye looking at target."""
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 1.0, 0.0])
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, [1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    r = np.vstack([x, y, z])                      # rows: camera axes in the table frame
    return to_matrix(r, -r @ eye)


def render(layout, camera_from_table):
    canvas = np.full((SIZE[1], SIZE[0]), 255, np.uint8)
    rvec, _ = cv2.Rodrigues(camera_from_table[:3, :3])
    tvec = camera_from_table[:3, 3]
    for i, marker_id in enumerate(layout.ids):
        corners_3d = layout.object_points[4 * i:4 * i + 4]
        px, _ = cv2.projectPoints(corners_3d, rvec, tvec, K, None)
        img = marker_image(marker_id)
        n = img.shape[0]
        src = np.float32([[0, 0], [n, 0], [n, n], [0, n]])    # TL, TR, BR, BL
        h = cv2.getPerspectiveTransform(src, px.reshape(4, 2).astype(np.float32))
        warped = cv2.warpPerspective(img, h, SIZE, flags=cv2.INTER_LINEAR, borderValue=255)
        mask = cv2.warpPerspective(np.full_like(img, 255), h, SIZE, flags=cv2.INTER_NEAREST)
        canvas[mask > 0] = warped[mask > 0]
    return canvas


@pytest.mark.parametrize('eye', [(0.05, -0.55, 0.55), (-0.2, -0.45, 0.70)])
def test_recovers_table_in_base(eye):
    layout = Layout(LAYOUT)
    camera_from_table = look_at(np.array(eye), [0.0, 0.0, 0.0])
    base_from_table = to_matrix(quaternion_rotation((0, 0, 0.3826834, 0.9238795)), (0.1, 0.6, -0.14))
    base_from_camera = base_from_table @ np.linalg.inv(camera_from_table)

    corners, ids, _ = make_detector()(render(layout, camera_from_table))
    found = ordered_corners(corners, ids, layout.ids)
    assert found is not None, f'tags not detected, ids={ids}'
    info = SimpleNamespace(k=K.ravel().tolist(), d=[0.0] * 5)
    frames = [(found, base_from_camera, 'camera_color_optical_frame')] * 3
    got, err_px, err_m, _ = solve(layout, info, frames)

    # What play needs: where the table's corners land in base_link. With two 5 cm tags,
    # sub-pixel corner noise tilts the fit slightly about the tag-to-tag line, which moves
    # heights more than x/y. (With exact corners the solve is exact.)
    corners_table = np.array([[sx * 0.366, sy * 0.194, 0.0, 1.0]
                              for sx in (-1, 1) for sy in (-1, 1)])
    diff = (corners_table @ got.T)[:, :3] - (corners_table @ base_from_table.T)[:, :3]
    assert np.abs(diff[:, :2]).max() < 0.003, diff
    assert np.abs(diff[:, 2]).max() < 0.005, diff
    assert err_m.max() < 0.002


def test_swapped_tag_ids_are_caught_by_the_error_check():
    """If the layout says tag 0 is where tag 1 really is, the fit must be poor, not silently wrong."""
    layout = Layout(LAYOUT)
    swapped = Layout({**LAYOUT, 'markers': [{**LAYOUT['markers'][0], 'rotation_deg': 45},
                                            LAYOUT['markers'][1]]})
    camera_from_table = look_at(np.array([0.05, -0.55, 0.55]), [0.0, 0.0, 0.0])
    corners, ids, _ = make_detector()(render(layout, camera_from_table))
    found = ordered_corners(corners, ids, layout.ids)
    info = SimpleNamespace(k=K.ravel().tolist(), d=[0.0] * 5)
    _, _, err_m, _ = solve(swapped, info, [(found, np.eye(4), 'cam')])
    assert err_m.max() > 0.005


def test_layout_with_unmeasured_values_names_them():
    with pytest.raises(ValueError, match='marker_side_m'):
        Layout({**LAYOUT, 'marker_side_m': None})


def test_arm_motion_while_sampling_is_rejected():
    layout = Layout(LAYOUT)
    camera_from_table = look_at(np.array([0.05, -0.55, 0.55]), [0.0, 0.0, 0.0])
    corners, ids, _ = make_detector()(render(layout, camera_from_table))
    found = ordered_corners(corners, ids, layout.ids)
    info = SimpleNamespace(k=K.ravel().tolist(), d=[0.0] * 5)
    moved = to_matrix(np.eye(3), (0.01, 0, 0))
    with pytest.raises(RuntimeError, match='moved'):
        solve(layout, info, [(found, np.eye(4), 'cam'), (found, moved, 'cam')])


def test_level_table_recovers_a_level_table_through_a_tilted_camera():
    """The wrist camera's mounting is off by 2 deg: the 8-corner solve sees a tilted table,
    the level solve recovers the true (level) pose from the two tag centers."""
    from vision.table_to_base_aruco import level_table
    layout = Layout(LAYOUT)
    eye = np.array([0.05, -0.10, 0.70])
    camera_from_table = look_at(eye, [0.0, 0.0, 0.0])
    image = render(layout, camera_from_table)
    found = ordered_corners(*make_detector()(image)[:2], layout.ids)
    assert found is not None
    # base_link == table (level, at the origin). The robot believes the camera is where it
    # is, but rotated by a 2 deg mounting error about the camera's own x axis.
    base_cam_true = np.linalg.inv(camera_from_table)
    error = cv2.Rodrigues(np.array([np.radians(2.0), 0.0, 0.0]))[0]
    base_cam_believed = base_cam_true.copy()
    base_cam_believed[:3, :3] = base_cam_true[:3, :3] @ error
    info = SimpleNamespace(k=K.ravel().tolist(), d=[0.0] * 5)
    frames = [(found, base_cam_believed, 'cam')] * 5

    tilted, *_ = solve(layout, info, frames)
    tilt = np.degrees(np.arccos(abs(tilted[2, 2])))
    assert tilt > 1.0                                    # the old solve inherits the error

    base_table, residuals, mismatch, correction, _, level = level_table(layout, info, frames)
    assert np.allclose(base_table[:3, :3], np.eye(3), atol=0.02)      # level, right yaw
    assert np.allclose(base_table[:3, 3], [0, 0, 0], atol=0.02)
    assert abs(mismatch) < 0.005 and residuals.max() < 0.005
    assert 0.3 < abs(correction) < 3.0


def test_saved_camera_correction_composes(tmp_path):
    """The saved camera_link correction undoes a mounting error, and a second (residual)
    measurement composes onto the first."""
    from vision.table_to_base_aruco import save_camera_correction
    base_link_cam = cv2.Rodrigues(np.array([0.3, -0.2, 2.0]))[0]       # some camera_link pose
    level = cv2.Rodrigues(np.array([0.0, np.radians(1.5), 0.0]))[0]     # base_link-frame fix
    path = tmp_path / 'c.yaml'
    first = save_camera_correction(path, base_link_cam, level, 'now')
    assert first == pytest.approx(1.5, abs=1e-6)
    stored = quaternion_rotation(__import__('yaml').safe_load(path.read_text())['rotation_xyzw_camera_link'])
    assert np.allclose(base_link_cam @ stored, level @ base_link_cam, atol=1e-9)
    corrected = base_link_cam @ stored
    second = save_camera_correction(path, corrected, level.T, 'later')   # undo it again
    assert second == pytest.approx(0.0, abs=1e-6)
