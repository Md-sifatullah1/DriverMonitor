import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import metrics  # noqa: E402

W, H = 640, 480


def _blank():
    return np.zeros((478, 3), dtype=np.float64)


def _set_eye(pts, idx, openness):
    """Place an eye of width 30 px; `openness` = vertical opening / width."""
    cx, cy, w = 100.0 + idx[0], 100.0, 30.0
    h = openness * w
    pts[idx[0], :2] = (cx - w / 2, cy)
    pts[idx[3], :2] = (cx + w / 2, cy)
    pts[idx[1], :2] = (cx - w / 6, cy - h / 2)
    pts[idx[2], :2] = (cx + w / 6, cy - h / 2)
    pts[idx[5], :2] = (cx - w / 6, cy + h / 2)
    pts[idx[4], :2] = (cx + w / 6, cy + h / 2)


def test_ear_open_vs_closed():
    pts = _blank()
    _set_eye(pts, metrics.RIGHT_EYE, 0.30)
    _set_eye(pts, metrics.LEFT_EYE, 0.30)
    open_ear = metrics.mean_ear(pts)
    _set_eye(pts, metrics.RIGHT_EYE, 0.02)
    _set_eye(pts, metrics.LEFT_EYE, 0.02)
    closed_ear = metrics.mean_ear(pts)
    assert open_ear == pytest.approx(0.30, abs=0.01)
    assert closed_ear < 0.05 < open_ear


def test_mar_closed_vs_yawn():
    pts = _blank()
    pts[78, :2], pts[308, :2] = (0, 0), (50, 0)
    for (a, b), x in zip(metrics.MOUTH_VERTICAL_PAIRS, (15, 25, 35)):
        pts[a, :2], pts[b, :2] = (x, -1), (x, 1)
    closed = metrics.mouth_aspect_ratio(pts)
    for (a, b), x in zip(metrics.MOUTH_VERTICAL_PAIRS, (15, 25, 35)):
        pts[a, :2], pts[b, :2] = (x, -20), (x, 20)
    yawn = metrics.mouth_aspect_ratio(pts)
    assert closed < 0.1
    assert yawn > 0.6


def _rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return {
        "x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis]


def _project(head_rotation):
    """Project the generic 3D face model for a known head rotation."""
    cam = metrics.camera_matrix(W, H)
    rvec, _ = cv2.Rodrigues(_rot("x", 180) @ head_rotation)  # model y-up -> camera y-down
    img, _ = cv2.projectPoints(metrics.MODEL_POINTS, rvec, np.array([0, 0, 600.0]), cam, np.zeros(4))
    pts = _blank()
    for i, p in zip(metrics.POSE_LANDMARKS, img.reshape(-1, 2)):
        pts[i, :2] = p
    return pts


def test_head_pose_neutral_is_zero():
    pitch, yaw, roll = metrics.head_pose(_project(np.eye(3)), W, H)
    assert abs(pitch) < 1 and abs(yaw) < 1 and abs(roll) < 1


@pytest.mark.parametrize("deg", [-30, -15, 15, 30])
def test_head_pose_pitch_round_trip(deg):
    pitch, yaw, roll = metrics.head_pose(_project(_rot("x", deg)), W, H)
    assert pitch == pytest.approx(deg, abs=1.5)      # positive = head down
    assert abs(yaw) < 1.5 and abs(roll) < 1.5


@pytest.mark.parametrize("deg", [-40, -20, -5, 5, 20, 40])
def test_head_pose_yaw_round_trip(deg):
    pitch, yaw, roll = metrics.head_pose(_project(_rot("y", deg)), W, H)
    assert yaw == pytest.approx(deg, abs=1.5)
    assert abs(pitch) < 1.5 and abs(roll) < 1.5


@pytest.mark.parametrize("deg", [-20, 20])
def test_head_pose_roll_round_trip(deg):
    pitch, yaw, roll = metrics.head_pose(_project(_rot("z", deg)), W, H)
    assert roll == pytest.approx(deg, abs=1.5)
    assert abs(pitch) < 1.5 and abs(yaw) < 1.5


def test_head_pose_combined_nod_and_turn():
    R = _rot("x", 20) @ _rot("y", -25)
    pitch, yaw, roll = metrics.head_pose(_project(R), W, H)
    assert pitch == pytest.approx(20, abs=2) and yaw == pytest.approx(-25, abs=2)
