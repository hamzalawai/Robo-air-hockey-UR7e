"""pick.launch.py publishes wrist->camera_link; composed with the RealSense's own
camera_link->depth_optical it must give back the measured wrist->depth_optical."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('launch_ros')

from ur7e import wrist_camera_tf as pick   # the launch file re-exports these


def rot(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@pytest.mark.parametrize('q', [(0, 0, 0, 1), (0.1, -0.2, 0.3, 0.9), (0, 0, 0.7071068, 0.7071068)])
def test_composition_gives_back_the_measured_depth_optical_rotation(q):
    q = np.array(q, float) / np.linalg.norm(q)
    link = pick.wrist_to_camera_link(tuple(q))
    composed = rot(link) @ rot(pick.LINK_TO_DEPTH_OPTICAL_XYZW)
    assert np.allclose(composed, rot(q), atol=1e-9)


def test_link_to_optical_is_rpy_minus90_0_minus90():
    # optical z (viewing direction) = link x (forward); optical x (image right) = -link y
    r = rot(pick.LINK_TO_DEPTH_OPTICAL_XYZW)
    assert np.allclose(r[:, 2], [1, 0, 0]) and np.allclose(r[:, 0], [0, -1, 0])
