"""Facial landmark detection using MediaPipe FaceLandmarker."""

from __future__ import annotations

import os
import urllib.request
from typing import Optional

import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "face_landmarker.task")


def ensure_model(path: str = DEFAULT_MODEL_PATH) -> str:
    """Download the model if it is missing and return its path."""
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"Downloading face model to {path} ...")
    try:
        urllib.request.urlretrieve(MODEL_URL, path + ".part")
        os.replace(path + ".part", path)
    except Exception as exc:
        if os.path.exists(path + ".part"):
            os.remove(path + ".part")
        raise RuntimeError(
            f"Could not download the face model ({exc}).\n"
            f"Download it manually from:\n  {MODEL_URL}\n"
            f"and save it as:\n  {path}\n(or pass --model /path/to/face_landmarker.task)"
        ) from exc
    return path


class FaceTracker:
    """Returns 478 face landmarks in pixel coordinates for one face per frame."""

    def __init__(self, model_path: Optional[str] = None):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        path = ensure_model(model_path or DEFAULT_MODEL_PATH)
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=path),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray, t: float) -> Optional[np.ndarray]:
        """Detect facial landmarks at frame time t (seconds)."""
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = int(t * 1000)
        if ts <= self._last_ts:  # MediaPipe requires strictly increasing timestamps.
            ts = self._last_ts + 1
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)
        if not result.face_landmarks:
            return None
        lm = result.face_landmarks[0]
        return np.array([(p.x * w, p.y * h, p.z * w) for p in lm], dtype=np.float64)

    def close(self) -> None:
        self._landmarker.close()
