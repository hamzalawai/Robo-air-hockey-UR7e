import math

import cv2
import numpy as np
import pytest

from vision.kalman import PuckKalmanFilter
from vision.puck_detector import PuckDetector


def test_tracks_velocity_and_reacquires_after_drop():
    tracker = PuckKalmanFilter(5.0, 0.001)
    for i in range(12):
        t = i / 60
        assert tracker.update(t, [(0.20 - 0.6 * t, 0.02 + 0.1 * t)], 0.17) == 0
    assert tracker.status == tracker.TRACKING
    assert tracker.state[2:] == pytest.approx((-0.6, 0.1), abs=0.01)
    tracker.update(0.20, [], 0.17)
    assert tracker.time_since_detection == pytest.approx(1 / 60)
    tracker.update(0.45, [], 0.17)
    assert tracker.status == tracker.LOST
    tracker.update(0.46, [(-0.2, -0.05)], 0.17)
    assert tracker.status == tracker.ACQUIRING
    assert tracker.state[:2] == pytest.approx((-0.2, -0.05))


def test_reflection_and_hue_wrap():
    tracker = PuckKalmanFilter(5.0, 0.001)
    tracker.update(0.0, [(0.1, 0.160)], 0.17)
    tracker.state[3] = 0.8
    tracker.update(0.025, [], 0.17)
    assert tracker.state[1] == pytest.approx(0.16)
    assert tracker.state[3] == pytest.approx(-0.8)

    image = np.zeros((100, 160, 3), dtype=np.uint8)
    cv2.rectangle(image, (0, 8), (159, 11), (0, 0, 255), -1)
    cv2.circle(image, (73, 54), 12, (0, 0, 255), -1)
    detector = PuckDetector([170, 100, 50], [10, 255, 255])
    found = detector.detect(image)
    assert (found.u, found.v) == pytest.approx((73, 54))
    assert found.radius == pytest.approx(12, abs=1)


def test_drag_restitution_and_late_or_nonfinite_observations():
    tracker = PuckKalmanFilter(.5, .002, bounce_restitution=.7,
                               linear_drag=.4, restitution_std=.08)
    tracker.update(1.0, [(0.1, .16)], .17)
    tracker.state[3] = 1.
    assert tracker.update(1.03, [(np.nan, .1)], .17) is None
    assert -0.70 < tracker.state[3] < -0.68
    before = tracker.state.copy()
    assert tracker.update(1.02, [(0, 0)], .17) is None
    np.testing.assert_array_equal(tracker.state, before)


def test_hit_reseeds_instead_of_dropping_the_puck():
    tracker = PuckKalmanFilter(.5, .002)
    for i in range(6):
        assert tracker.update(i / 30, [(0.0, 0.0)], .17) == 0
    assert tracker.status == tracker.TRACKING
    # struck: 2 m/s along x from t = 0.2 s, far outside the filter's gate
    for i in range(1, 5):
        t = 5 / 30 + i / 30
        assert tracker.update(t, [(2.0 * i / 30, 0.0)], .17) == 0
    assert tracker.status == tracker.TRACKING
    assert tracker.state[:2] == pytest.approx((8 / 30, 0.0), abs=0.005)
    assert tracker.state[2] == pytest.approx(2.0, abs=0.2)


def test_motion_blurred_streak_is_a_candidate():
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    green = (60, 160, 40)   # BGR, hue ~ 50 in OpenCV
    cv2.circle(image, (100, 100), 20, green, -1)
    cv2.circle(image, (180, 100), 20, green, -1)
    cv2.rectangle(image, (100, 80), (180, 120), green, -1)   # 120 x 40 px stadium
    strict = PuckDetector([33, 90, 40], [85, 255, 255], 3, 120)
    loose = PuckDetector([33, 90, 40], [85, 255, 255], 3, 120, 0.25, 0.25)
    found = loose.detect(image)
    assert found is not None and (found.u, found.v) == pytest.approx((140, 100), abs=1)
    assert found.area_radius == pytest.approx(math.sqrt((80 * 40 + math.pi * 400) / math.pi), rel=0.05)
    assert strict.detect(image) is None
