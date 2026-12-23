from __future__ import annotations

import math
import time
from typing import Final, NewType

__all__ = [
    "ZERO_DURATION",
    "Duration",
    "Monotonic",
    "WallTime",
    "as_seconds",
    "deadline_in",
    "duration",
    "elapsed_since",
    "now_mono",
    "now_wall",
    "remaining",
]

Monotonic = NewType("Monotonic", float)
WallTime = NewType("WallTime", float)
Duration = NewType("Duration", float)

ZERO_DURATION: Final[Duration] = Duration(0.0)


def now_mono() -> Monotonic:
    return Monotonic(time.monotonic())


def now_wall() -> WallTime:
    return WallTime(time.time())


def deadline_in(d: Duration) -> Monotonic:
    return Monotonic(time.monotonic() + float(d))


def remaining(deadline: Monotonic) -> Duration:
    return Duration(float(deadline) - time.monotonic())


def elapsed_since(start: Monotonic) -> Duration:
    return Duration(time.monotonic() - float(start))


def as_seconds(d: Duration) -> float:
    return float(d)


def duration(seconds: float) -> Duration:
    if math.isnan(seconds):
        raise ValueError("Duration cannot be NaN")
    return Duration(seconds)
