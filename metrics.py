"""Facial metrics computed from MediaPipe face landmarks.

Landmarks are provided in pixel coordinates as a NumPy array
of shape (478, 2) or (478, 3).
"""
from __future__ import annotations

import math

import numpy as np

# MediaPipe eye landmarks: outer corner, upper points,
# inner corner and lower points.
RIGHT_EYE = [33, 160, 158, 133, 153, 144]   # subject's right eye
LEFT_EYE = [362, 385, 387, 263, 373, 380]   # subject's left eye

# Inner-lip pairs and mouth corners.
MOUTH_VERTICAL_PAIRS = [(82, 87), (13, 14), (312, 317)]
MOUTH_CORNERS = (78, 308)

# Nose tip, chin, outer eye corners and mouth corners.
POSE_LANDMARKS = [1, 152, 33, 263, 61, 291]

# Generic 3D face model in millimetres, with the nose tip at the origin.
# Coordinate convention: x right, y up, z towards the camera.
MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0),
    ],
    dtype=np.float64,
)


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a[:2], float) - np.asarray(b[:2], float)))


def eye_aspect_ratio(pts: np.ndarray, idx: list[int]) -> float:
    """Calculate Eye Aspect Ratio (Soukupova & Cech, 2016)."""
    p1, p2, p3, p4, p5, p6 = (pts[i] for i in idx)
    horizontal = _dist(p1, p4)
    if horizontal < 1e-6:
        return 0.0
    return (_dist(p2, p6) + _dist(p3, p5)) / (2.0 * horizontal)


def mean_ear(pts: np.ndarray) -> float:
    """Average EAR of both eyes."""
    return 0.5 * (eye_aspect_ratio(pts, RIGHT_EYE) + eye_aspect_ratio(pts, LEFT_EYE))


def mouth_aspect_ratio(pts: np.ndarray) -> float:
    """Calculate the ratio of average mouth opening to mouth width."""
    width = _dist(pts[MOUTH_CORNERS[0]], pts[MOUTH_CORNERS[1]])
    if width < 1e-6:
        return 0.0
    heights = [_dist(pts[a], pts[b]) for a, b in MOUTH_VERTICAL_PAIRS]
    return float(np.mean(heights)) / width


def _wrap180(angle: float) -> float:
    """Wrap an angle in degrees to [-180, 180)."""
    return (angle + 180.0) % 360.0 - 180.0


def camera_matrix(width: int, height: int) -> np.ndarray:
    """Approximate camera intrinsics using the image dimensions."""
    focal = float(width)
    return np.array(
        [[focal, 0, width / 2.0], [0, focal, height / 2.0], [0, 0, 1]], dtype=np.float64
    )


def head_pose(pts: np.ndarray, width: int, height: int):
    """Estimate head pitch, yaw and roll in degrees using solvePnP.

    Positive pitch: head tilted down.
    Positive yaw: nose turns towards the right of the image.
    Positive roll: right side of the image rises.

    Returns None if pose estimation fails.
    """
    import cv2  # Keep mathematical utilities independent of OpenCV.

    image_points = np.array([pts[i][:2] for i in POSE_LANDMARKS], dtype=np.float64)
    cam = camera_matrix(width, height)
    ok, rvec, tvec = cv2.solvePnP(
        MODEL_POINTS, image_points, cam, np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return None
    rot, _ = cv2.Rodrigues(rvec)

    # Convert the model coordinates to the camera frame by undoing
    # the 180-degree rotation about the x-axis.
    # Extract angles from R = Rx(pitch) @ Ry(yaw) @ Rz(roll).
    r = np.diag([1.0, -1.0, -1.0]) @ rot
    pitch = math.degrees(math.atan2(-r[1, 2], r[2, 2]))
    yaw = math.degrees(math.asin(max(-1.0, min(1.0, r[0, 2]))))
    roll = math.degrees(math.atan2(-r[0, 1], r[0, 0]))
    return float(pitch), float(yaw), float(roll)


def face_width_px(pts: np.ndarray) -> float:
    """Distance between the outer eye corners in pixels (proxy for range)."""
    return _dist(pts[33], pts[263])
