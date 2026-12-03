"""Evaluate the monitor on labelled videos.

Reports accuracy, precision, recall, F1 score and detection delay.
A video is classified as drowsy if the selected alert level is
reached at least once after calibration.
"""
from __future__ import annotations

import argparse
import csv
import os
from typing import List, Optional

import cv2

from engine import ALARM, WARNING, Config, DrowsinessEngine


def analyze_video(path: str, tracker, config: Config) -> List:
    """Process a video and return the detection status of each frame."""
    from app import extract_features

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    engine = DrowsinessEngine(config)
    out, n = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = n / fps
        n += 1
        h, w = frame.shape[:2]
        pts = tracker.process(frame, t)
        out.append(engine.update(t, extract_features(pts, w, h)))
    cap.release()
    return out


def first_alert_time(statuses, level: int) -> Optional[float]:
    for s in statuses:
        if not s.calibrating and s.level >= level:
            return s.t
    return None


def prf(tp: int, fp: int, fn: int, tn: int):
    total = tp + fp + fn + tn
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return acc, prec, rec, f1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", help="CSV with columns video,label[,onset_s]")
    ap.add_argument("--level", choices=["warning", "alarm"], default="alarm")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=None, help="write per-video results CSV")
    args = ap.parse_args()

    from face_tracker import FaceTracker

    level = ALARM if args.level == "alarm" else WARNING
    base = os.path.dirname(os.path.abspath(args.labels))
    tracker = FaceTracker(args.model)
    cfg = Config()

    rows, delays = [], []
    tp = fp = fn = tn = 0
    with open(args.labels, newline="") as f:
        for rec in csv.DictReader(f):
            path = rec["video"] if os.path.isabs(rec["video"]) else os.path.join(base, rec["video"])
            truth = rec["label"].strip().lower() == "drowsy"
            onset = float(rec["onset_s"]) if rec.get("onset_s") else 0.0
            statuses = analyze_video(path, tracker, cfg)
            t_alert = first_alert_time(statuses, level)
            pred = t_alert is not None
            if truth and pred:
                tp += 1
                delays.append(max(0.0, t_alert - onset))
            elif truth:
                fn += 1
            elif pred:
                fp += 1
            else:
                tn += 1
            rows.append([rec["video"], "drowsy" if truth else "alert", "drowsy" if pred else "alert",
                         "" if t_alert is None else f"{t_alert:.2f}"])
            print(f"{rec['video']:40s} truth={'drowsy' if truth else 'alert ':6s} "
                  f"pred={'drowsy' if pred else 'alert ':6s} first_alert={t_alert}")
    tracker.close()

    acc, prec, rec_, f1 = prf(tp, fp, fn, tn)
    print("\n=== Results (alert level >= %s) ===" % args.level)
    print(f"videos={tp + fp + fn + tn}  TP={tp} FP={fp} FN={fn} TN={tn}")
    print(f"accuracy={acc:.3f}  precision={prec:.3f}  recall={rec_:.3f}  F1={f1:.3f}")
    if delays:
        print(f"mean detection delay after onset: {sum(delays) / len(delays):.2f} s")

    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["video", "truth", "predicted", "first_alert_s"])
            w.writerows(rows)


if __name__ == "__main__":
    main()
