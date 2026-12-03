import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from engine import ALARM, OK, WARNING, Config, DrowsinessEngine, Features  # noqa: E402

FPS = 30.0
DT = 1.0 / FPS
OPEN = Features(ear=0.30, mar=0.05, pitch=0.0, yaw=0.0)
CLOSED = Features(ear=0.08, mar=0.05, pitch=0.0, yaw=0.0)


class Sim:
    """Drives the engine with a constant feature vector for some seconds."""

    def __init__(self, cfg=None):
        self.e = DrowsinessEngine(cfg or Config())
        self.t = 0.0
        self.last = None

    def run(self, seconds, feats):
        worst = OK
        for _ in range(int(round(seconds * FPS))):
            self.last = self.e.update(self.t, feats() if callable(feats) else feats)
            worst = max(worst, self.last.level)
            self.t += DT
        return worst

    def calibrate(self):
        self.run(6.0, OPEN)
        assert self.e.calibrated


def test_calibration_learns_baseline_and_is_silent():
    s = Sim()
    worst = s.run(6.0, OPEN)
    assert s.e.calibrated
    assert abs(s.e.base_ear - 0.30) < 1e-6
    assert worst == OK


def test_no_alerts_for_normal_driving_with_blinks():
    s = Sim()
    s.calibrate()
    # a 0.25 s blink every 4 s for 90 s
    def blink():
        phase = s.t % 4.0
        return CLOSED if phase < 0.25 else OPEN
    assert s.run(90.0, blink) == OK


def test_microsleep_triggers_warning_then_alarm():
    s = Sim()
    s.calibrate()
    s.run(2.0, OPEN)
    assert s.run(0.9, CLOSED) == WARNING
    assert s.run(1.0, CLOSED) == ALARM
    assert any("eyes closed" in r for r in s.last.reasons)


def test_alarm_clears_when_eyes_open_again():
    s = Sim()
    s.calibrate()
    s.run(2.0, CLOSED)
    s.run(1.0, OPEN)
    assert s.last.level == OK


def test_perclos_raises_warning_with_frequent_long_blinks():
    s = Sim()
    s.calibrate()
    # eyes closed 0.5 s out of every 3 s ~ 17 % PERCLOS, no single long closure
    def slow_blinks():
        return CLOSED if (s.t % 3.0) < 0.5 else OPEN
    worst = s.run(70.0, slow_blinks)
    assert worst == WARNING
    assert any("PERCLOS" in r for r in s.last.reasons)


def test_yawns_accumulate_to_warning():
    s = Sim()
    s.calibrate()
    yawn = Features(ear=0.30, mar=0.8)
    for i in range(2):
        s.run(1.5, yawn)
        s.run(5.0, OPEN)
    assert s.run(1.0, OPEN) == OK  # two yawns are not enough
    s.run(1.5, yawn)
    assert s.run(1.0, OPEN) == WARNING
    assert s.last.yawns_recent == 3


def test_short_mouth_opening_is_not_a_yawn():
    s = Sim()
    s.calibrate()
    for _ in range(5):
        s.run(0.4, Features(ear=0.30, mar=0.8))   # talking / laughing
        s.run(2.0, OPEN)
    assert s.last.yawns_recent == 0


def test_head_nod_warns_then_alarms():
    s = Sim()
    s.calibrate()
    nod = Features(ear=0.30, mar=0.05, pitch=25.0)
    assert s.run(1.2, nod) == WARNING
    assert s.run(1.5, nod) == ALARM


def test_looking_away_is_distraction():
    s = Sim()
    s.calibrate()
    away = Features(ear=0.30, mar=0.05, yaw=-45.0)
    assert s.run(1.0, away) == OK            # a quick mirror check is fine
    assert s.run(1.5, away) == WARNING
    assert s.run(2.5, away) == ALARM


def test_face_missing_escalates():
    s = Sim()
    s.calibrate()
    assert s.run(1.0, None) == OK
    assert s.run(1.5, None) == WARNING
    assert s.run(2.5, None) == ALARM
    assert not s.last.face_found


def test_recalibrate_resets_state():
    s = Sim()
    s.calibrate()
    s.e.reset()
    assert not s.e.calibrated
    assert s.e.update(s.t, OPEN).calibrating
