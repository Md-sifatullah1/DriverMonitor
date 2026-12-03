"""Cross-platform audio alerts with generated fallback sounds."""
from __future__ import annotations

import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import wave

from engine import ALARM, OK, WARNING


def _make_wav(path: str, freq: float, duration: float, volume: float = 0.8, rate: int = 22050) -> None:
    n = int(rate * duration)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = bytearray()
        for i in range(n):
            # Short fade in/out to avoid clicks.
            env = min(1.0, i / 200.0, (n - i) / 200.0)
            sample = volume * env * math.sin(2 * math.pi * freq * i / rate)
            frames += struct.pack("<h", int(sample * 32767))
        w.writeframes(bytes(frames))


class AlertPlayer:
    """Play audio alerts based on the current detection level."""

    WARN_INTERVAL = 3.0
    ALARM_INTERVAL = 0.8

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._last = 0.0
        self._proc = None
        self._dir = tempfile.mkdtemp(prefix="driver_monitor_")

        audio_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "assets",
            "audio"
        )

        self._warn_wav = os.path.join(audio_dir, "warning.wav")
        self._alarm_wav = os.path.join(audio_dir, "alarm.wav")

        # Generate default sounds if custom audio is unavailable.
        if not os.path.isfile(self._warn_wav):
            self._warn_wav = os.path.join(self._dir, "warn.wav")
            _make_wav(self._warn_wav, 660, 0.25)

        if not os.path.isfile(self._alarm_wav):
            self._alarm_wav = os.path.join(self._dir, "alarm.wav")
            _make_wav(self._alarm_wav, 1200, 0.5, volume=1.0)

    def update(self, level: int) -> None:
        if not self.enabled or level == OK:
            return
        now = time.monotonic()
        interval = self.ALARM_INTERVAL if level == ALARM else self.WARN_INTERVAL
        if now - self._last < interval:
            return
        if self._proc is not None and self._proc.poll() is None:
            return  # Previous sound still playing.
        self._last = now
        self._play(self._alarm_wav if level == ALARM else self._warn_wav)

    def _play(self, wav: str) -> None:
        try:
            if sys.platform.startswith("win"):
                import winsound
                winsound.PlaySound(wav, winsound.SND_FILENAME | winsound.SND_ASYNC)
                return
            player = None
            if sys.platform == "darwin":
                player = shutil.which("afplay")
            else:
                player = shutil.which("paplay") or shutil.which("aplay")
            if player:
                self._proc = subprocess.Popen(
                    [player, wav], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
                return
        except Exception:
            pass
        sys.stdout.write("\a")
        sys.stdout.flush()

    def close(self) -> None:
        shutil.rmtree(self._dir, ignore_errors=True)
