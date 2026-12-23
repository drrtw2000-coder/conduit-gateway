from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from typing import TYPE_CHECKING, Iterable

import orjson

from kernel.types import CircuitStatus, Route, RouteState
from state.protocols import Snapshot, StateBus

if TYPE_CHECKING:
    from state.budgets import BudgetService

__all__ = ["DashboardBroadcaster"]

log = logging.getLogger(__name__)


class DashboardBroadcaster:
    def __init__(
        self,
        bus: StateBus,
        budgets: "BudgetService | None" = None,
        *,
        tick_hz: float = 2.0,
    ) -> None:
        if tick_hz <= 0:
            raise ValueError("tick_hz must be > 0")
        self._bus = bus
        self._budgets = budgets
        self._interval = 1.0 / tick_hz
        self._clients: set[asyncio.Queue[bytes]] = set()
        self._last_version = -1
        self._last_payload: bytes | None = None

    async def run(self) -> None:
        while True:
            await asyncio.sleep(self._interval)
            current_version = self._bus.state_version
            if current_version == self._last_version:
                continue

            # CRITICAL FIX: Offload synchronous serialization to prevent event loop blocking.
            # With 500+ routes, orjson.dumps + dict construction can block for 5-10ms.
            payload = await asyncio.to_thread(self._serialize_system_state, current_version)
            self._last_version = current_version
            self._last_payload = payload
            self.broadcast(payload)

    def register(self) -> asyncio.Queue[bytes]:
        # CRITICAL FIX: maxsize=10 (was 1) to survive browser GC pauses and heavy
        # DOM rendering without disconnecting the client.
        queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=10)
        if self._last_payload is not None:
            # Pre-seed with the last known state so the client renders immediately.
            queue.put_nowait(self._last_payload)
        self._clients.add(queue)
        return queue

    def unregister(self, queue: asyncio.Queue[bytes]) -> None:
        self._clients.discard(queue)

    def broadcast(self, payload: bytes) -> None:
        dead_clients: set[asyncio.Queue[bytes]] = set()
        for queue in self._clients:
            if queue.full():
                # CRITICAL FIX: Drop oldest frame instead of disconnecting the client.
                # A debugging dashboard should never drop the connection because the
                # UI was busy rendering.
                with suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            try:
                queue.put_nowait(payload)
            except asyncio.QueueFull:
                # Only mark dead if put still fails after the eviction (race condition).
                dead_clients.add(queue)
        for queue in dead_clients:
            self._clients.discard(queue)

    @property
    def client_count(self) -> int:
        return len(self._clients)

    def _serialize_system_state(self, version: int) -> bytes:
        """Deep serialization of all system state for debugging.

        Runs in a background thread (via asyncio.to_thread) to avoid blocking
        the event loop. Emits a rich payload including concurrency slots,
        rate headroom, key health, IQ observations, and tail latency.
        """
        routes_payload = []

        # Snapshot budget state once outside the loop — O(providers) not O(routes).
        budgets_snap = self._budgets.snapshot() if self._budgets is not None else {}

        for route, state, circuit in self._bus.dashboard_routes():
            budget_info = budgets_snap.get(route.provider, {})
            keys_info = budget_info.get("keys", [])

            active_keys = sum(1 for k in keys_info if k.get("state") == "active")
            dead_keys = sum(1 for k in keys_info if k.get("state") == "dead")

            routes_payload.append(
                {
                    "k": str(route.key),
                    "p": str(route.provider),
                    "m": str(route.model),
                    "iq_c": route.iq_curated,
                    "iq_o": (int(state.iq_observed) if state.iq_observed is not None else None),
                    "iq_v": (
                        round(state.iq_variance, 2) if state.iq_variance is not None else None
                    ),
                    "c": _circuit_code(circuit.state.value),
                    "sr": round(state.success_posterior.mean, 3),
                    "a": round(state.success_posterior.alpha, 1),
                    "b": round(state.success_posterior.beta, 1),
                    "l_ewma": int(state.latency_ewma_s * 1000),
                    "l_p95": int(state.latency_p95_s * 1000),
                    "f": state.consecutive_failures,
                    "h": round(budget_info.get("headroom", 0.0), 3),
                    "sem_cap": budget_info.get("sem_capacity", 0),
                    "sem_avail": budget_info.get("sem_available", 0),
                    "keys_active": active_keys,
                    "keys_dead": dead_keys,
                    "cost_in": route.cost.input_per_1m_usd,
                    "cost_out": route.cost.output_per_1m_usd,
                }
            )

        # Enforce deterministic alphabetical ordering — prevents virtual DOM thrash
        # and fixes the state-tab sorting issue on the frontend.
        routes_payload.sort(key=lambda x: x["k"])

        return orjson.dumps({"v": version, "r": routes_payload})

    @staticmethod
    def serialize_routes(
        version: int,
        routes: Iterable[tuple[Route, RouteState, CircuitStatus]],
    ) -> bytes:
        """Legacy helper retained for external callers (e.g. admin snapshots)."""
        payload_routes = []
        for route, state, circuit in routes:
            payload_routes.append(
                {
                    "k": str(route.key),
                    "p": str(route.provider),
                    "m": str(route.model),
                    # Unified schema: iq_c matches _serialize_system_state
                    "iq_c": route.iq_curated,
                    "iq_o": (int(state.iq_observed) if state.iq_observed is not None else None),
                    "c": _circuit_code(circuit.state.value),
                    "sr": round(state.success_posterior.mean, 3),
                    "l": int(state.latency_ewma_s * 1000),
                    "f": state.consecutive_failures,
                }
            )
        # Enforce deterministic ordering to match _serialize_system_state
        payload_routes.sort(key=lambda x: x["k"])
        return orjson.dumps({"v": version, "r": payload_routes})

    @staticmethod
    def serialize(snap: Snapshot) -> bytes:
        return DashboardBroadcaster.serialize_routes(
            snap.state_version,
            ((rs.route, rs.state, rs.state.circuit) for rs in snap.routes),
        )


def _circuit_code(state: str) -> int:
    if state == "open":
        return 1
    if state == "half_open":
        return 2
    return 0
