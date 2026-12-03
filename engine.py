"""Drowsiness / distraction decision logic.

Pure Python (no OpenCV or MediaPipe), so it can be unit-tested with synthetic
signals and reused with any landmark source.

Signals and rules (all thresholds are in `Config` and easy to tune):

* Eye closure  - eyes count as closed when EAR < closed_ratio * personal baseline.
                 One long closure is a micro-sleep: warning at >= 0.7 s,
                 alarm at >= 1.5 s. A normal blink is ~0.1-0.4 s and is ignored.
* PERCLOS      - fraction of time the eyes were closed over the last 60 s.
                 Warning at >= 15 %, alarm at >= 30 %.
* Yawning      - mouth wide open (MAR above threshold) for >= 1 s counts as a yawn.
                 Warning when 3 or more yawns occur within 10 minutes.
* Head nod     - head pitched down by > 15 deg versus baseline for >= 1 s (warning)
                 or >= 2.5 s (alarm).
* Distraction  - head turned > 30 deg from baseline for >= 2 s (warning) / 4 s (alarm).
* No face      - face not visible for >= 2 s (warning) / 4 s (alarm).

The first `calib_seconds` seconds, during which the driver should look at the
road normally with eyes open, are used to learn the personal baselines.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from statistics import median
from typing import Deque, List, Optional, Tuple

OK, WARNING, ALARM = 0, 1, 2
LEVEL_NAMES = {OK: "OK", WARNING: "WARNING", ALARM: "ALARM"}


@dataclass
class Config:
    calib_seconds: float = 5.0
    calib_min_samples: int = 30

    # Eyes
    closed_ratio: float = 0.75
    closure_warn_s: float = 0.7
    closure_alarm_s: float = 1.5
    perclos_window_s: float = 60.0
    perclos_min_window_s: float = 20.0
    perclos_warn: float = 0.15
    perclos_alarm: float = 0.30

    # Yawning
    yawn_mar: float = 0.6
    yawn_min_s: float = 1.0
    yawns_warn_count: int = 3
    yawn_window_s: float = 600.0

    # Head pose (degrees relative to baseline)
    nod_deg: float = 15.0
    nod_warn_s: float = 1.0
    nod_alarm_s: float = 2.5
    turn_deg: float = 30.0
    turn_warn_s: float = 2.0
    turn_alarm_s: float = 4.0

    # Face missing
    no_face_warn_s: float = 2.0
    no_face_alarm_s: float = 4.0

    ear_smooth_frames: int = 3


@dataclass
class Features:
    """Per-frame facial measurements. None indicates a missing face."""
    ear: float
    mar: float
    pitch: float = 0.0
    yaw: float = 0.0


@dataclass
class Status:
    t: float
    level: int = OK
    reasons: List[str] = field(default_factory=list)
    calibrating: bool = False
    calib_progress: float = 0.0
    face_found: bool = True
    ear: float = 0.0
    mar: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    perclos: float = 0.0
    closure_s: float = 0.0
    yawns_recent: int = 0

    @property
    def level_name(self) -> str:
        return LEVEL_NAMES[self.level]


class DrowsinessEngine:
    def __init__(self, config: Optional[Config] = None):
        self.cfg = config or Config()
        self.reset()

    def reset(self) -> None:
        """Clear baselines and history to restart calibration."""
        self._calib_start: Optional[float] = None
        self._calib: List[Features] = []
        self.calibrated = False
        self.base_ear = 0.0
        self.base_pitch = 0.0
        self.base_yaw = 0.0

        self._ear_buf: Deque[float] = deque(maxlen=self.cfg.ear_smooth_frames)
        self._last_t: Optional[float] = None
        # (timestamp, duration, eyes closed) samples for PERCLOS
        self._closed_hist: Deque[Tuple[float, float, bool]] = deque()
        self._timers = {"closure": None, "nod": None, "turn": None, "noface": None}
        self._yawn_start: Optional[float] = None
        self._yawn_times: Deque[float] = deque()

    def _timer(self, name: str, active: bool, t: float) -> float:
        """Return the duration of a continuous condition in seconds."""
        if not active:
            self._timers[name] = None
            return 0.0
        if self._timers[name] is None:
            self._timers[name] = t
        return t - self._timers[name]

    def _finish_calibration(self) -> None:
        self.base_ear = median(f.ear for f in self._calib)
        self.base_pitch = median(f.pitch for f in self._calib)
        self.base_yaw = median(f.yaw for f in self._calib)
        self.calibrated = True

    def update(self, t: float, feats: Optional[Features]) -> Status:
        """Process one frame and return the current status."""
        cfg = self.cfg
        st = Status(t=t, face_found=feats is not None)
        dt = 0.0 if self._last_t is None else min(max(t - self._last_t, 0.0), 0.5)
        self._last_t = t

        # Calibration
        if not self.calibrated:
            st.calibrating = True
            if feats is not None:
                if self._calib_start is None:
                    self._calib_start = t
                self._calib.append(feats)
                st.ear, st.mar, st.pitch, st.yaw = feats.ear, feats.mar, feats.pitch, feats.yaw
            if self._calib_start is not None:
                elapsed = t - self._calib_start
                st.calib_progress = min(1.0, elapsed / cfg.calib_seconds)
                if elapsed >= cfg.calib_seconds and len(self._calib) >= cfg.calib_min_samples:
                    self._finish_calibration()
                    st.calibrating = False
            return st

        # Face missing
        missing_s = self._timer("noface", feats is None, t)
        if feats is None:
            # Reset eye and head timers when measurements are unavailable.
            for k in ("closure", "nod", "turn"):
                self._timers[k] = None
            self._ear_buf.clear()
            self._yawn_start = None
            if missing_s >= cfg.no_face_alarm_s:
                st.level, st.reasons = ALARM, ["driver not visible"]
            elif missing_s >= cfg.no_face_warn_s:
                st.level, st.reasons = WARNING, ["face not detected"]
            st.perclos = self._perclos()
            st.yawns_recent = self._recent_yawns(t)
            return st

        # Smooth EAR over recent frames.
        self._ear_buf.append(feats.ear)
        ear = sum(self._ear_buf) / len(self._ear_buf)
        st.ear, st.mar, st.pitch, st.yaw = ear, feats.mar, feats.pitch, feats.yaw

        level = OK
        reasons: List[str] = []

        def raise_level(new: int, why: str) -> None:
            nonlocal level
            level = max(level, new)
            reasons.append(why)

        # Prolonged eye closure
        closed = ear < cfg.closed_ratio * self.base_ear
        closure = self._timer("closure", closed, t)
        st.closure_s = closure
        self._closed_hist.append((t, dt, closed))
        if closure >= cfg.closure_alarm_s:
            raise_level(ALARM, f"eyes closed {closure:.1f}s")
        elif closure >= cfg.closure_warn_s:
            raise_level(WARNING, f"eyes closing {closure:.1f}s")

        # PERCLOS
        st.perclos = self._perclos()
        if st.perclos >= cfg.perclos_alarm:
            raise_level(ALARM, f"PERCLOS {st.perclos:.0%}")
        elif st.perclos >= cfg.perclos_warn:
            raise_level(WARNING, f"PERCLOS {st.perclos:.0%}")

        # Count a yawn when the mouth closes after a sustained opening.
        if feats.mar > cfg.yawn_mar:
            if self._yawn_start is None:
                self._yawn_start = t
        elif self._yawn_start is not None:
            if t - self._yawn_start >= cfg.yawn_min_s:
                self._yawn_times.append(t)
            self._yawn_start = None
        st.yawns_recent = self._recent_yawns(t)
        if st.yawns_recent >= cfg.yawns_warn_count:
            raise_level(WARNING, f"{st.yawns_recent} yawns recently")

        # Head nod (positive pitch indicates downward movement)
        nod = self._timer("nod", feats.pitch - self.base_pitch > cfg.nod_deg, t)
        if nod >= cfg.nod_alarm_s:
            raise_level(ALARM, "head nodding forward")
        elif nod >= cfg.nod_warn_s:
            raise_level(WARNING, "head dropping")

        # Looking away
        turn = self._timer("turn", abs(feats.yaw - self.base_yaw) > cfg.turn_deg, t)
        if turn >= cfg.turn_alarm_s:
            raise_level(ALARM, "looking away from road")
        elif turn >= cfg.turn_warn_s:
            raise_level(WARNING, "distracted")

        st.level, st.reasons = level, reasons
        return st

    def _perclos(self) -> float:
        if not self._closed_hist:
            return 0.0
        newest = self._closed_hist[-1][0]
        cutoff = newest - self.cfg.perclos_window_s
        while self._closed_hist and self._closed_hist[0][0] < cutoff:
            self._closed_hist.popleft()
        total = sum(dt for _, dt, _ in self._closed_hist)
        if total < self.cfg.perclos_min_window_s:
            return 0.0
        closed = sum(dt for _, dt, c in self._closed_hist if c)
        return closed / total

    def _recent_yawns(self, t: float) -> int:
        cutoff = t - self.cfg.yawn_window_s
        while self._yawn_times and self._yawn_times[0] < cutoff:
            self._yawn_times.popleft()
        return len(self._yawn_times)
