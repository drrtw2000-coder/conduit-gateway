"""
Session pinning and affinity.

A session is the unit of conversational continuity. Pinning is workload-
conditional:

- AGENT: hard pin to a route during a tool sequence (formats diverge
  between providers; mid-sequence switch breaks tool history). Provider
  pin persists until tool sequence completes.
- CHAT, CODE, EXTRACT: soft pin via session_affinity feature only.
- ESSAY, BULK: no pinning.

Pinning is *never* derived from message content. Sessions come from
X-Session-Id header (validated at edge); absent header means session is
the request_id (one-off, no affinity).
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Final

from kernel.clock import Duration, Monotonic, as_seconds, now_mono
from kernel.identity import ProviderName, RouteKey, SessionId
from kernel.types import WorkloadClass

__all__ = ["SessionState", "SessionTracker"]


log = logging.getLogger(__name__)


_TTL_S: Final[float] = 15 * 60.0
_MAX_SESSIONS: Final[int] = 2000
_UNPIN_AFTER_FAILURES: Final[int] = 3
_RECENT_SUCCESS_DECAY_S: Final[float] = 300.0


_HARD_PIN_WORKLOADS = frozenset({WorkloadClass.AGENT})
_SOFT_PIN_WORKLOADS = frozenset({WorkloadClass.CHAT, WorkloadClass.CODE, WorkloadClass.EXTRACT})


@dataclass(slots=True)
class SessionState:
    pinned_route: RouteKey | None = None
    pinned_provider: ProviderName | None = None
    consecutive_failures: int = 0
    recent_successes: dict[RouteKey, list[Monotonic]] = field(default_factory=dict)
    last_used: Monotonic = field(default_factory=now_mono)


class SessionTracker:
    """
    Single-process session affinity store.

    LRU eviction at capacity. TTL-based eviction on read.
    """

    def __init__(
        self,
        *,
        max_sessions: int = _MAX_SESSIONS,
        ttl: Duration | None = None,
        unpin_after: int = _UNPIN_AFTER_FAILURES,
    ) -> None:
        if max_sessions <= 0:
            raise ValueError("max_sessions must be positive")
        self._sessions: OrderedDict[SessionId, SessionState] = OrderedDict()
        self._max = max_sessions
        self._ttl_s = as_seconds(ttl) if ttl else _TTL_S
        self._unpin_after = unpin_after

    # ----- Read API ------------------------------------------------------

    def pin_for(
        self,
        session: SessionId,
        workload: WorkloadClass,
    ) -> RouteKey | None:
        if workload not in _HARD_PIN_WORKLOADS:
            return None
        st = self._touch(session)
        return st.pinned_route if st else None

    def recent_successes(self, session: SessionId) -> dict[str, int]:
        st = self._touch(session)
        if st is None:
            return {}
        now_s = float(now_mono())
        out: dict[str, int] = {}
        for rk, ts_list in list(st.recent_successes.items()):
            fresh = [t for t in ts_list if now_s - float(t) < _RECENT_SUCCESS_DECAY_S]
            if fresh:
                st.recent_successes[rk] = fresh
                out[str(rk)] = len(fresh)
            else:
                del st.recent_successes[rk]
        return out

    # ----- Write API -----------------------------------------------------

    def record_success(
        self,
        session: SessionId,
        route: RouteKey,
        workload: WorkloadClass,
    ) -> None:
        st = self._touch(session)
        if st is None:
            st = self._get_or_create(session)
        st.last_used = now_mono()
        st.consecutive_failures = 0
        st.recent_successes.setdefault(route, []).append(st.last_used)
        if workload in _HARD_PIN_WORKLOADS:
            st.pinned_route = route
            provider = ProviderName(str(route).split("/", 1)[0])
            st.pinned_provider = provider

    def record_failure(
        self,
        session: SessionId,
        route: RouteKey,
        workload: WorkloadClass,
        capability_mismatch: bool = False,
    ) -> None:
        st = self._touch(session)
        if st is None:
            return
        st.last_used = now_mono()
        if st.pinned_route != route:
            return
        if capability_mismatch:
            log.info("session %s: unpinning %s (capability mismatch)", str(session)[:8], route)
            st.pinned_route = None
            st.pinned_provider = None
            st.consecutive_failures = 0
            return
        st.consecutive_failures += 1
        if st.consecutive_failures >= self._unpin_after:
            log.info(
                "session %s: unpinning %s after %d failures",
                str(session)[:8],
                route,
                st.consecutive_failures,
            )
            st.pinned_route = None
            st.pinned_provider = None
            st.consecutive_failures = 0

    def clear_pin(self, session: SessionId) -> None:
        st = self._touch(session)
        if st is None:
            return
        st.pinned_route = None
        st.pinned_provider = None
        st.consecutive_failures = 0

    # ----- Internals -----------------------------------------------------

    def _touch(self, session: SessionId) -> SessionState | None:
        st = self._sessions.get(session)
        if st is None:
            return None
        if float(now_mono()) - float(st.last_used) > self._ttl_s:
            del self._sessions[session]
            return None
        self._sessions.move_to_end(session)
        return st

    def _get_or_create(self, session: SessionId) -> SessionState:
        existing = self._sessions.get(session)
        if existing is not None:
            self._sessions.move_to_end(session)
            return existing
        while len(self._sessions) >= self._max:
            self._sessions.popitem(last=False)
        st = SessionState()
        self._sessions[session] = st
        return st

    def stats(self) -> dict[str, int]:
        return {
            "active": len(self._sessions),
            "pinned": sum(1 for s in self._sessions.values() if s.pinned_route),
        }
