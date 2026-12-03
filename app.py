"""Driver attention monitor - live webcam or recorded video.

Examples
--------
    python app.py                     # default webcam
    python app.py --source 1          # second camera
    python app.py --source clip.mp4   # analyse a recorded video
    python app.py --no-sound --log session.csv

Keys:  q / ESC = quit   r = recalibrate   m = mute / unmute

Only a prototype, not a complete safety device.
Test it parked or with recorded video - never fully rely on it if you love to live 👀
"""

from __future__ import annotations

import argparse
import csv
import time
from typing import Optional

import cv2
import numpy as np

import metrics
from alerts import AlertPlayer
from engine import ALARM, OK, WARNING, Config, DrowsinessEngine, Features, Status

COLORS = {OK: (80, 200, 80), WARNING: (0, 200, 255), ALARM: (0, 0, 255)}  # BGR


def extract_features(pts: Optional[np.ndarray], width: int, height: int) -> Optional[Features]:
    """Extract facial metrics for the detection engine."""
    if pts is None:
        return None
    pose = metrics.head_pose(pts, width, height)
    pitch, yaw = (pose[0], pose[1]) if pose else (0.0, 0.0)
    return Features(ear=metrics.mean_ear(pts), mar=metrics.mouth_aspect_ratio(pts), pitch=pitch, yaw=yaw)


def draw_overlay(frame: np.ndarray, st: Status, pts: Optional[np.ndarray], muted: bool) -> None:
    h, w = frame.shape[:2]
    color = COLORS[st.level]

    if pts is not None:
        for idx in metrics.RIGHT_EYE + metrics.LEFT_EYE + [13, 14, 78, 308]:
            cv2.circle(frame, (int(pts[idx][0]), int(pts[idx][1])), 2, (255, 200, 0), -1)

    # Status bar
    cv2.rectangle(frame, (0, 0), (w, 44), (30, 30, 30), -1)
    if st.calibrating:
        title = "CALIBRATING - look at the road, eyes open"
        color = (200, 200, 200)
        bar = int(w * st.calib_progress)
        cv2.rectangle(frame, (0, 40), (bar, 44), (0, 200, 255), -1)
    else:
        title = st.level_name + (": " + ", ".join(st.reasons) if st.reasons else "")
    cv2.putText(frame, title, (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

    lines = [
        f"EAR {st.ear:.2f}   MAR {st.mar:.2f}",
        f"pitch {st.pitch:+.0f}  yaw {st.yaw:+.0f}",
        f"PERCLOS(60s) {st.perclos:.0%}   closure {st.closure_s:.1f}s",
        f"yawns(10min) {st.yawns_recent}" + ("   [muted]" if muted else ""),
        ]
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (10, h - 12 - 22 * (len(lines) - 1 - i)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    if st.level == ALARM and int(time.time() * 4) % 2 == 0:  # Flashing alarm border
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 12)


def main() -> None:
    ap = argparse.ArgumentParser(description="Driver attention / drowsiness monitor")
    ap.add_argument("--source", default="0", help="camera index (0,1,..) or path to a video file")
    ap.add_argument("--model", default=None, help="path to face_landmarker.task (auto-downloaded if omitted)")
    ap.add_argument("--log", default=None, help="write per-frame CSV log to this file")
    ap.add_argument("--no-sound", action="store_true", help="disable audio alerts")
    ap.add_argument("--no-display", action="store_true", help="run headless (no window)")
    ap.add_argument("--calib-seconds", type=float, default=Config.calib_seconds)
    args = ap.parse_args()

    # Allow --help without loading MediaPipe.
    from face_tracker import FaceTracker

    source = int(args.source) if args.source.isdigit() else args.source
    is_file = not isinstance(source, int)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video source: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    tracker = FaceTracker(args.model)
    engine = DrowsinessEngine(Config(calib_seconds=args.calib_seconds))
    player = AlertPlayer(enabled=not args.no_sound and not is_file)  # Disable audio for video files.

    log_file = writer = None
    if args.log:
        log_file = open(args.log, "w", newline="")
        writer = csv.writer(log_file)
        writer.writerow(["t", "level", "reasons", "ear", "mar", "pitch", "yaw", "perclos", "closure_s", "face"])

    t0 = time.monotonic()
    frame_no = 0
    muted = False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # Use video timestamps for reproducible results.
            t = frame_no / fps if (is_file and fps > 0) else time.monotonic() - t0
            frame_no += 1
            if not is_file:
                frame = cv2.flip(frame, 1)  # Mirror webcam view.

            h, w = frame.shape[:2]
            pts = tracker.process(frame, t)
            st = engine.update(t, extract_features(pts, w, h))
            player.update(st.level)

            if writer:
                writer.writerow([f"{t:.3f}", st.level_name, "; ".join(st.reasons), f"{st.ear:.3f}",
                                 f"{st.mar:.3f}", f"{st.pitch:.1f}", f"{st.yaw:.1f}",
                                 f"{st.perclos:.3f}", f"{st.closure_s:.2f}", int(st.face_found)])

            if not args.no_display:
                draw_overlay(frame, st, pts, muted)
                cv2.imshow("Driver monitor", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    engine.reset()
                if key == ord("m"):
                    muted = not muted
                    player.enabled = not muted and not is_file
    finally:
        cap.release()
        tracker.close()
        player.close()
        if log_file:
            log_file.close()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

