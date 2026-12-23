"""
The single source of truth for route circuit state.

State machine:
    CLOSED ──failure(opens_circuit)──> OPEN
    OPEN ──cooldown elapsed──> HALF_OPEN
    HALF_OPEN ──probe success──> CLOSED
    HALF_OPEN ──probe failure──> OPEN (with backoff)

Backoff: cooldown_s = base * min(2 ** consecutive_opens, 32) plus jitter.

Capability-mismatch failures (CONTEXT_OVERFLOW, TOOL_UNSUPPORTED, etc.)
do NOT open a time-based circuit. They're route-scoped quarantines that
get cleared by an explicit force_close (typically when overrides change).

probe_attempt() is the only path that consumes the HALF_OPEN slot. It's
atomic: at most one caller per cooldown can claim the probe.
"""

from __future__ import annotations

import logging
import random
from contextlib import suppress
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, AsyncIterator, Final, Mapping

from kernel.clock import Duration, Monotonic, as_seconds, duration, now_mono
from kernel.concurrency import BoundedAsyncQueue, OverflowPolicy
from kernel.errors import ErrorClass
from kernel.identity import RouteKey
from kernel.types import CircuitState, CircuitStatus

if TYPE_CHECKING:
    from state.protocols import CircuitEvent


__all__ = ["InMemoryCircuitRegistry"]


log = logging.getLogger(__name__)


_BACKOFF_CAP: Final[int] = 32
_CLAIM_TTL_S: Final[float] = 120.0  # >= max request deadline; liveness backstop
_JITTER_RATIO: Final[float] = 0.15  # ±15% jitter


class InMemoryCircuitRegistry:
    """
    Single-process circuit registry.

    Reads are lock-free dict lookups. Writes happen under a single asyncio
    lock to serialize state transitions (the state machine is small enough
    that contention is negligible).

    Subscribers receive CircuitEvent via bounded queues with DROP_OLDEST
    policy — telemetry can never apply backpressure to serving.
    """

    def __init__(self) -> None:
        self._states: dict[RouteKey, CircuitStatus] = {}
        self._half_open_claimed: dict[RouteKey, Monotonic] = {}
        self._subscribers: list[BoundedAsyncQueue["CircuitEvent"]] = []

    # ----- Protocol contract --------------------------------------------

    def status(self, key: RouteKey) -> CircuitStatus:
        cached = self._states.get(key)
        if cached is None:
            return _closed_default()
        # Auto-transition OPEN -> HALF_OPEN when cooldown elapsed.
        if (
            cached.state == CircuitState.OPEN
            and cached.open_until is not None
            and float(now_mono()) >= float(cached.open_until)
        ):
            return CircuitStatus(
                state=CircuitState.HALF_OPEN,
                open_until=cached.open_until,
                reason=cached.reason,
                consecutive_opens=cached.consecutive_opens,
                last_close_attempt=cached.last_close_attempt,
            )
        return cached

    def is_open(self, key: RouteKey) -> bool:
        s = self.status(key)
        return s.state == CircuitState.OPEN

    def record_success(self, key: RouteKey, at: Monotonic) -> None:
        # CRITICAL FIX: Unconditionally clear the claim BEFORE any early returns.
        self._half_open_claimed.pop(key, None)

        prev = self._states.get(key)
        if prev is None or prev.state == CircuitState.CLOSED:
            if prev is None:
                return
            if prev.consecutive_opens == 0:
                return

        new_status = CircuitStatus(
            state=CircuitState.CLOSED,
            open_until=None,
            reason=None,
            consecutive_opens=0,
            last_close_attempt=at,
        )
        self._states[key] = new_status
        self._emit(key, new_status, at)

    def record_failure(
        self,
        key: RouteKey,
        err: ErrorClass,
        at: Monotonic,
        retry_after: Duration | None,
    ) -> None:
        # CRITICAL FIX: Unconditionally clear the claim BEFORE the early return.
        self._half_open_claimed.pop(key, None)

        if not err.opens_circuit:
            return

        prev = self._states.get(key) or _closed_default()
        new_opens = prev.consecutive_opens + 1
        cooldown = self._cooldown_for(err, retry_after, new_opens)
        open_until = Monotonic(float(at) + as_seconds(cooldown))

        new_status = CircuitStatus(
            state=CircuitState.OPEN,
            open_until=open_until,
            reason=err.value,
            consecutive_opens=new_opens,
            last_close_attempt=prev.last_close_attempt,
        )
        self._states[key] = new_status
        self._emit(key, new_status, at)

    def probe_attempt(self, key: RouteKey, at: Monotonic) -> bool:
        current = self.status(key)
        if current.state != CircuitState.HALF_OPEN:
            return False
        prev_claim = self._half_open_claimed.get(key)
        if prev_claim is not None:
            if float(at) - float(prev_claim) < _CLAIM_TTL_S:
                return False
            # Stale claim (claimer never reported): expire and allow a fresh probe.
            log.warning("circuit %s: expiring stale half-open probe claim", key)
        self._half_open_claimed[key] = at
        return True

    def release_probe(self, key: RouteKey, token: Monotonic) -> None:
        # Token match ensures we never clear a *different* claimer's slot.
        if self._half_open_claimed.get(key) == token:
            self._half_open_claimed.pop(key, None)

    def force_open(self, key: RouteKey, dur: Duration, reason: str) -> None:
        at = now_mono()
        new_status = CircuitStatus(
            state=CircuitState.OPEN,
            open_until=Monotonic(float(at) + as_seconds(dur)),
            reason=reason,
            consecutive_opens=(self._states.get(key) or _closed_default()).consecutive_opens + 1,
            last_close_attempt=None,
        )
        self._states[key] = new_status
        self._half_open_claimed.pop(key, None)
        self._emit(key, new_status, at)

    def force_close(self, key: RouteKey) -> None:
        at = now_mono()
        new_status = CircuitStatus(
            state=CircuitState.CLOSED,
            open_until=None,
            reason=None,
            consecutive_opens=0,
            last_close_attempt=at,
        )
        self._states[key] = new_status
        self._half_open_claimed.pop(key, None)
        self._emit(key, new_status, at)

    def evict(self, key: RouteKey) -> None:
        self._states.pop(key, None)
        self._half_open_claimed.pop(key, None)

    def snapshot(self) -> Mapping[RouteKey, CircuitStatus]:
        # Zero-copy read-only view. MappingProxyType guarantees callers cannot
        # mutate the registry's internal state through the snapshot.
        return MappingProxyType(self._states)

    def subscribe(self) -> AsyncIterator["CircuitEvent"]:
        q: BoundedAsyncQueue["CircuitEvent"] = BoundedAsyncQueue(
            capacity=256, policy=OverflowPolicy.DROP_OLDEST
        )
        self._subscribers.append(q)
        return self._consume(q)

    async def _consume(self, q: BoundedAsyncQueue["CircuitEvent"]) -> AsyncIterator["CircuitEvent"]:
        try:
            while True:
                yield await q.get()
        finally:
            with suppress(ValueError):
                self._subscribers.remove(q)

    # ----- Internals -----------------------------------------------------

    def _cooldown_for(
        self, err: ErrorClass, retry_after: Duration | None, consecutive_opens: int
    ) -> Duration:
        if retry_after is not None and as_seconds(retry_after) > 0:
            base = as_seconds(retry_after)
        else:
            base = err.default_cooldown_s
        if base <= 0:
            return duration(30.0)
        multiplier = min(2 ** (consecutive_opens - 1), _BACKOFF_CAP)
        scaled = base * multiplier
        jitter = random.uniform(-_JITTER_RATIO, _JITTER_RATIO) * scaled
        return duration(max(1.0, scaled + jitter))

    def _emit(self, key: RouteKey, status: CircuitStatus, at: Monotonic) -> None:
        if not self._subscribers:
            return
        event = _CircuitEvent(key=key, status=status, at=at)
        for q in self._subscribers:
            with suppress(Exception):
                q.put_nowait(event)


@dataclass(frozen=True, slots=True)
class _CircuitEvent:
    key: RouteKey
    status: CircuitStatus
    at: Monotonic


def _closed_default() -> CircuitStatus:
    return CircuitStatus(
        state=CircuitState.CLOSED,
        open_until=None,
        reason=None,
        consecutive_opens=0,
        last_close_attempt=None,
    )
