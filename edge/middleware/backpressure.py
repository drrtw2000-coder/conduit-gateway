"""
Backpressure via in-flight request tracking.

Rejects requests when the system is approaching saturation, preventing the
thundering-herd stampede where many requests pass a point-in-time admission
check and then all block on budget semaphores.

This is a single-writer (the admission middleware, running on the serving
event loop) counter, so the lock is cheap.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Final

log = logging.getLogger(__name__)

_MAX_IN_FLIGHT: Final[int] = 500
_SATURATION_THRESHOLD: Final[float] = 0.85
_WINDOW_S: Final[float] = 1.0


@dataclass(slots=True)
class BackpressureState:
    """
    Tracks in-flight requests and recent admission decisions.

    Thread-safety: designed for single-threaded asyncio (the serving loop).
    """

    in_flight: int = 0
    rejected_in_window: int = 0
    admitted_in_window: int = 0
    window_start: float = field(default_factory=time.monotonic)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def try_admit(self) -> bool:
        """
        Attempt to admit a request. Returns True if admitted.

        Uses a simple in-flight counter with a saturation threshold: once the
        counter reaches _MAX_IN_FLIGHT, further requests are rejected until
        in-flight slots free up.
        """
        async with self._lock:
            now = time.monotonic()
            if now - self.window_start > _WINDOW_S:
                self.window_start = now
                self.rejected_in_window = 0
                self.admitted_in_window = 0

            if self.in_flight >= _MAX_IN_FLIGHT:
                self.rejected_in_window += 1
                return False

            self.in_flight += 1
            self.admitted_in_window += 1
            return True

    async def release(self) -> None:
        """Release a slot when a request completes."""
        async with self._lock:
            self.in_flight = max(0, self.in_flight - 1)

    @property
    def utilization(self) -> float:
        return self.in_flight / _MAX_IN_FLIGHT

    def stats(self) -> dict[str, int | float]:
        return {
            "in_flight": self.in_flight,
            "max_in_flight": _MAX_IN_FLIGHT,
            "utilization": self.utilization,
            "rejected_in_window": self.rejected_in_window,
            "admitted_in_window": self.admitted_in_window,
        }
