"""
StateBus: the single fanout for Outcomes.

The orchestration layer emits one Outcome per served request. The bus
delivers it synchronously to in-process consumers (RouteStateProjector,
TenantRegistry.record_usage, audit log) and asynchronously to subscribers
(telemetry sinks, conversation log).

snapshot() composes a Snapshot for Brain by combining RouteRegistry and
the latest projected RouteStates.

Phase 6 adds EvalOutcome support. Eval facts are projected into
RouteState.workload_iq via EWMA and Welford variance, and bump
state_version so the Brain sees fresh IQ.
"""

from __future__ import annotations

import asyncio
import bisect
import json
import logging
import re
import threading
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, AsyncIterator, Final, Iterator, Sequence

from kernel.clock import Monotonic, now_mono
from kernel.concurrency import BoundedAsyncQueue, OverflowPolicy, RingBuffer
from kernel.identity import ModelName, RouteKey
from kernel.types import (
    POSTERIOR_HALF_LIFE_S,
    POSTERIOR_IDLE_THRESHOLD_S,
    BetaPosterior,
    CircuitState,
    CircuitStatus,
    EvalOutcome,
    Outcome,
    Route,
    RouteSnapshot,
    RouteState,
    WorkloadClass,
)
from state.circuits import InMemoryCircuitRegistry
from state.routes import InMemoryRouteRegistry
from state.tenants import InMemoryTenantRegistry

if TYPE_CHECKING:
    from telemetry.feedback import FeedbackObserver

__all__ = ["RouteStateProjector", "StateBus"]


log = logging.getLogger(__name__)

_LATENCY_EWMA_ALPHA: Final[float] = 0.20
_EWMA_ALPHA = 0.20

# Extracts "llama-3.1" from "llama-3.1-405b-instruct" or "meta-llama/llama-3.1-70b"
_FAMILY_RE: Final[re.Pattern[str]] = re.compile(r"^([a-zA-Z0-9]+(?:[-.][a-zA-Z0-9]+)?)(?:-|$|/)")


class RouteStateProjector:
    """Subscribes to outcomes, maintains live RouteState per RouteKey."""

    def __init__(
        self,
        persist_path: Path | None = None,
        observer: "FeedbackObserver | None" = None,
    ) -> None:
        self._states: dict[RouteKey, _MutableRouteState] = {}
        self._persist_path = persist_path
        self._observer = observer
        self._io_lock = threading.Lock()
        self._load()

    def apply(self, outcome: Outcome) -> None:
        st = self._states.get(outcome.route)
        is_new = st is None
        if is_new:
            st = _MutableRouteState()
            self._states[outcome.route] = st

        # Capture posterior before mutation for observability
        alpha_b, beta_b = st.success_posterior.alpha, st.success_posterior.beta

        st.apply(outcome)

        # Emit the mutation to the observer (skip brand-new routes initializing)
        if self._observer is not None and not is_new:
            self._observer.register_outcome(
                outcome,
                (alpha_b, beta_b),
                (st.success_posterior.alpha, st.success_posterior.beta),
            )

    def apply_eval(self, outcome: EvalOutcome) -> None:
        st = self._states.get(outcome.route)
        if st is None:
            st = _MutableRouteState()
            self._states[outcome.route] = st
        st.apply_eval(outcome)

        if self._observer is not None:
            self._observer.register_eval(outcome)

    def get(self, key: RouteKey, circuit: CircuitStatus) -> RouteState:
        st = self._states.get(key)
        if st is None:
            return _default_state(circuit)
        return st.frozen(circuit)

    def all_keys(self) -> Sequence[RouteKey]:
        return tuple(self._states)

    def _extract_family(self, model: ModelName) -> str:
        s = str(model).lower()
        if "/" in s:
            s = s.split("/", 1)[-1]  # strip provider prefix if present
        m = _FAMILY_RE.match(s)
        return m.group(1) if m else s

    def seed_lineage(
        self,
        added: tuple[Route, ...],
        registry: "InMemoryRouteRegistry",
    ) -> None:
        """Seed new routes with decayed state from their closest sibling.

        Prevents the Brain's scorer from heavily penalizing newly discovered
        models due to a cold BetaPosterior prior.
        """
        if not added:
            return

        # Build a lookup of existing routes (excluding the newly added ones)
        added_keys = {a.key for a in added}
        existing_routes = [r for r in registry.all() if r.key not in added_keys]

        for new_route in added:
            if new_route.key in self._states:
                continue  # Already has state (e.g. recovered from deprecation)

            new_family = self._extract_family(new_route.model)

            # Find siblings: same provider, same family, different exact model
            siblings = [
                r
                for r in existing_routes
                if r.provider == new_route.provider
                and self._extract_family(r.model) == new_family
                and r.key != new_route.key
            ]

            if not siblings:
                continue

            # Pick the sibling with the most accumulated evidence
            best_sibling = max(
                siblings,
                key=lambda r: (
                    self._states.get(r.key, _MutableRouteState()).success_posterior.alpha
                    + self._states.get(r.key, _MutableRouteState()).success_posterior.beta
                ),
            )

            sibling_state = self._states.get(best_sibling.key)
            if sibling_state is None:
                continue

            # Seed with 50% decayed evidence to account for variant uncertainty
            decay = 0.5
            new_state = _MutableRouteState()
            new_state.success_posterior = BetaPosterior(
                alpha=1.0 + (sibling_state.success_posterior.alpha - 1.0) * decay,
                beta=1.0 + (sibling_state.success_posterior.beta - 1.0) * decay,
            )
            # Assume slightly worse latency due to cold cache / larger model size
            new_state.latency_ewma_s = sibling_state.latency_ewma_s * 1.15
            new_state.latency_p95_s = sibling_state.latency_p95_s * 1.15
            new_state.iq_observed = sibling_state.iq_observed
            new_state.workload_iq = dict(sibling_state.workload_iq)

            self._states[new_route.key] = new_state
            log.info(
                "Lineage seeded: %s inherited from %s (alpha=%.1f, beta=%.1f, iq=%.0f)",
                new_route.key,
                best_sibling.key,
                new_state.success_posterior.alpha,
                new_state.success_posterior.beta,
                new_state.iq_observed or 0,
            )

    def snapshot_for_persist(self) -> dict[str, dict]:
        """MUST be called on the event-loop thread. No awaits => single-threaded =>
        safe to iterate self._states even while apply() runs between calls."""
        out: dict[str, dict] = {}
        for key, st in self._states.items():
            out[str(key)] = {
                "alpha": st.success_posterior.alpha,
                "beta": st.success_posterior.beta,
                "latency_ewma_s": st.latency_ewma_s,
                "consecutive_failures": st.consecutive_failures,
                "latency_window": list(st._latency_window),  # copy, not view
            }
        return out

    def persist(self, snapshot: dict[str, dict] | None = None) -> None:
        if not self._persist_path:
            return
        if snapshot is None:
            # Fallback for direct/test calls; unsafe off-loop, so only used on-loop.
            snapshot = self.snapshot_for_persist()
        payload = json.dumps(snapshot)
        tmp = self._persist_path.with_suffix(".tmp")
        with self._io_lock:
            try:
                tmp.write_text(payload, encoding="utf-8")
                tmp.replace(self._persist_path)
            except Exception:
                log.exception("Failed to persist route state snapshot")

    def _load(self) -> None:
        if not self._persist_path or not self._persist_path.exists():
            return
        try:
            data = json.loads(self._persist_path.read_text(encoding="utf-8"))
            for key_str, d in data.items():
                st = _MutableRouteState()
                st.success_posterior = BetaPosterior(alpha=d["alpha"], beta=d["beta"])
                st.latency_ewma_s = d["latency_ewma_s"]
                st.consecutive_failures = d["consecutive_failures"]
                # Restore sliding window to avoid P95 amnesia
                window = d.get("latency_window", [])
                st._latency_window = sorted(window)
                if st._latency_window:
                    st.latency_p95_s = st._latency_window[int(0.95 * (len(st._latency_window) - 1))]
                self._states[RouteKey(key_str)] = st
            log.info("RouteStateProjector loaded %d states from disk", len(self._states))
        except Exception:
            log.exception("Failed to load route state snapshot")


class _MutableRouteState:
    __slots__ = (  # noqa: RUF023
        "consecutive_failures",
        "iq_observed",
        "iq_variance",
        "last_event_at",
        "latency_ewma_s",
        "latency_p95_s",
        "success_posterior",
        "workload_iq",
        "_latency_window",
        "_welford_count",
        "_welford_m2",
        "_welford_mean",
        "_frozen_cache",
        "_frozen_circuit",
    )

    def __init__(self) -> None:
        self.success_posterior = BetaPosterior.prior()
        self.latency_ewma_s = 0.0
        self.latency_p95_s = 0.0
        self.last_event_at: Monotonic | None = None
        self.iq_observed: float | None = None
        self.iq_variance: float | None = None
        self.workload_iq: dict[WorkloadClass, float] = {}
        self.consecutive_failures = 0
        self._latency_window: list[float] = []
        # Welford online variance accumulators per workload
        self._welford_count: dict[WorkloadClass, int] = {}
        self._welford_mean: dict[WorkloadClass, float] = {}
        self._welford_m2: dict[WorkloadClass, float] = {}
        self._frozen_cache: RouteState | None = None
        self._frozen_circuit: CircuitStatus | None = None

    def apply(self, outcome: Outcome) -> None:
        # ARCHITECTURAL FIX: Hybrid decay — per-event decay for load-responsiveness cap,
        # plus time-based decay only after real idle gaps.
        self.success_posterior = self.success_posterior.decayed(
            0.995
        )  # load-responsiveness cap (unchanged)
        if self.last_event_at is not None:
            dt = max(0.0, float(outcome.at) - float(self.last_event_at))
            if dt > POSTERIOR_IDLE_THRESHOLD_S:  # forget stale bursts after a gap
                self.success_posterior = self.success_posterior.decayed(
                    0.5 ** (dt / POSTERIOR_HALF_LIFE_S)
                )
        # Beta update
        self.success_posterior = self.success_posterior.updated(
            success=outcome.succeeded, weight=1.0
        )
        # Latency EWMA: half-life ~3 successful calls
        if outcome.succeeded:
            a = _LATENCY_EWMA_ALPHA
            self.latency_ewma_s = (
                a * outcome.latency_s + (1 - a) * self.latency_ewma_s
                if self.latency_ewma_s > 0
                else outcome.latency_s
            )
            bisect.insort(self._latency_window, outcome.latency_s)
            if len(self._latency_window) > 100:
                self._latency_window.pop(0)
            self.latency_p95_s = self._latency_window[int(0.95 * (len(self._latency_window) - 1))]
            self.consecutive_failures = 0
        else:
            self.consecutive_failures += 1
        self.last_event_at = outcome.at
        self._frozen_cache = None  # Invalidate cache

    def apply_eval(self, outcome: EvalOutcome) -> None:
        wl = outcome.workload
        measured_iq = max(0.0, min(100.0, outcome.score * 100.0))
        current = self.workload_iq.get(wl, self.iq_observed or 50.0)
        new = _EWMA_ALPHA * measured_iq + (1 - _EWMA_ALPHA) * current
        self.workload_iq[wl] = new

        # Welford online variance for this workload
        if wl not in self._welford_count:
            self._welford_count[wl] = 0
            self._welford_mean[wl] = 0.0
            self._welford_m2[wl] = 0.0

        self._welford_count[wl] += 1
        count = self._welford_count[wl]
        delta = new - self._welford_mean[wl]
        self._welford_mean[wl] += delta / count
        delta2 = new - self._welford_mean[wl]
        self._welford_m2[wl] += delta * delta2

        if count > 1:
            self.iq_variance = self._welford_m2[wl] / (count - 1)

        # Recompute global iq_observed from all workload IQs
        if self.workload_iq:
            self.iq_observed = sum(self.workload_iq.values()) / len(self.workload_iq)

        self.last_event_at = outcome.at
        self._frozen_cache = None  # Invalidate cache

    def frozen(self, circuit: CircuitStatus) -> RouteState:
        # Return cached frozen state if circuit hasn't changed
        if self._frozen_cache is not None and self._frozen_circuit == circuit:
            return self._frozen_cache

        self._frozen_circuit = circuit
        self._frozen_cache = RouteState(
            circuit=circuit,
            success_posterior=self.success_posterior,
            latency_ewma_s=self.latency_ewma_s,
            latency_p95_s=self.latency_p95_s,
            last_event_at=self.last_event_at,
            iq_observed=self.iq_observed,
            iq_variance=self.iq_variance,
            workload_iq=dict(self.workload_iq),
            consecutive_failures=self.consecutive_failures,
        )
        return self._frozen_cache


def _default_state(circuit: CircuitStatus) -> RouteState:
    return RouteState(
        circuit=circuit,
        success_posterior=BetaPosterior.prior(),
        latency_ewma_s=0.0,
        latency_p95_s=0.0,
        last_event_at=None,
        iq_observed=None,
        iq_variance=None,
        workload_iq={},
        consecutive_failures=0,
    )


@dataclass(frozen=True, slots=True)
class _Snapshot:
    routes: tuple[RouteSnapshot, ...]
    at: Monotonic
    state_version: int


class StateBus:
    """The single emit point for Outcomes and EvalOutcomes."""

    def __init__(
        self,
        registry: InMemoryRouteRegistry,
        circuits: InMemoryCircuitRegistry,
        tenants: InMemoryTenantRegistry,
        projector: RouteStateProjector,
        snapshot_min_interval_s: float = 0.0,
    ) -> None:
        self._registry = registry
        self._circuits = circuits
        self._tenants = tenants
        self._projector = projector
        self._subscribers: list[BoundedAsyncQueue[Outcome]] = []
        self._eval_subscribers: list[BoundedAsyncQueue[EvalOutcome]] = []
        self._event_version = 0
        self._telemetry_ring: RingBuffer[Outcome] = RingBuffer(capacity=16_384)
        self._persist_task: asyncio.Task[None] | None = None
        # T5-A: background tasks (eval loop, shadow, capability restorer) now run
        # on a separate thread and call emit()/emit_eval(). The version counter
        # must be protected against concurrent increments from that thread.
        self._version_lock = threading.Lock()

        # ARCHITECTURAL FIX: Snapshot caching
        self._cached_snapshot: _Snapshot | None = None
        self._cached_snapshot_version: int = -1

        # C4+M11: throttle injection replaces the old test-only environment
        # sniff (which silently throttled subprocesses too). 0.0 disables
        # throttling; production wires 0.05 via TelemetrySettings.
        self._snapshot_min_interval_s = float(snapshot_min_interval_s)

        # H6: capture the loop thread that constructed the bus so an
        # off-loop emit() can marshal _schedule_persist() back to it.
        try:
            self._main_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            self._main_loop = None

    @property
    def state_version(self) -> int:
        # C3 (hygiene): state_version mixes _event_version (lock-guarded) and
        # registry.version() (unguarded). Both components are STRICTLY
        # MONOTONIC, so the composite can never repeat. The fast-path equality
        # check in snapshot() therefore cannot serve stale data. Do NOT
        # "fix" this with a cross-registry lock — that would be a per-snapshot
        # bottleneck with no correctness benefit.
        return self._event_version + self._registry.version() * 10_000_000

    @property
    def telemetry_ring(self) -> RingBuffer[Outcome]:
        return self._telemetry_ring

    def dashboard_routes(self) -> Iterator[tuple[Route, RouteState, CircuitStatus]]:
        circuit_snap = self._circuits.snapshot()
        for route in self._registry.iter_routes():
            circuit = circuit_snap.get(route.key, _default_circuit())
            yield route, self._projector.get(route.key, circuit), circuit

    def _schedule_persist(self) -> None:
        if self._persist_task is not None and not self._persist_task.done():
            return  # drop-if-busy: never stack persist tasks
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = self._main_loop
            if loop is None or loop.is_closed():
                return
            loop.call_soon_threadsafe(self._schedule_persist)
            return
        snap = self._projector.snapshot_for_persist()  # built on loop thread => race-free
        self._persist_task = loop.create_task(
            asyncio.to_thread(self._projector.persist, snap),
            name="projector-persist",
        )
        self._persist_task.add_done_callback(self._on_persist_done)

    @staticmethod
    def _on_persist_done(task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        exc = task.exception()  # retrieve => no "never retrieved" warning
        if exc is not None:
            log.error("projector persist failed: %s", exc)

    def emit(self, outcome: Outcome) -> None:
        # Synchronous in-process updates first.
        self._projector.apply(outcome)
        self._tenants.record_usage(
            outcome.tenant,
            outcome.cost_usd if outcome.bill_tenant else 0.0,
            outcome.prompt_tokens + outcome.completion_tokens,
        )
        with self._version_lock:
            self._event_version += 1
            # M6: compute should_persist under the version lock so the
            # %1000 check is race-free against concurrent emit() threads.
            should_persist = self._event_version % 1000 == 0
        if should_persist:
            self._schedule_persist()
        self._telemetry_ring.push(outcome)

        # Async fanout to subscribers (best-effort).
        for q in self._subscribers:
            with suppress(Exception):
                q.put_nowait(outcome)

    # Note: emit_eval intentionally does NOT call tenants.record_usage.
    # Eval traffic is best-effort and unbilled by design — eval outcomes
    # feed the projector (for selection/circuit state) but must never
    # debit tenant budgets. Keep this asymmetric with emit() on purpose.
    def emit_eval(self, outcome: EvalOutcome) -> None:
        self._projector.apply_eval(outcome)
        with self._version_lock:
            self._event_version += 1
            # M6: eval outcomes also bump the version and trigger persistence
            # so on-disk state stays fresh under eval-heavy traffic.
            should_persist = self._event_version % 1000 == 0
        if should_persist:
            self._schedule_persist()
        for q in self._eval_subscribers:
            with suppress(Exception):
                q.put_nowait(outcome)

    def subscribe(self) -> AsyncIterator[Outcome]:
        q: BoundedAsyncQueue[Outcome] = BoundedAsyncQueue(
            capacity=1024, policy=OverflowPolicy.DROP_OLDEST
        )
        self._subscribers.append(q)
        return self._consume(q)

    def subscribe_eval(self) -> AsyncIterator[EvalOutcome]:
        q: BoundedAsyncQueue[EvalOutcome] = BoundedAsyncQueue(
            capacity=1024, policy=OverflowPolicy.DROP_OLDEST
        )
        self._eval_subscribers.append(q)
        return self._consume_eval(q)

    async def _consume(self, q: BoundedAsyncQueue[Outcome]) -> AsyncIterator[Outcome]:
        try:
            while True:
                yield await q.get()
        finally:
            with suppress(ValueError):
                self._subscribers.remove(q)

    async def _consume_eval(self, q: BoundedAsyncQueue[EvalOutcome]) -> AsyncIterator[EvalOutcome]:
        try:
            while True:
                yield await q.get()
        finally:
            with suppress(ValueError):
                self._eval_subscribers.remove(q)

    def snapshot(self) -> _Snapshot:
        current_version = self.state_version

        if self._cached_snapshot is not None and self._cached_snapshot_version == current_version:
            return self._cached_snapshot

        # Throttle snapshot rebuilds to ~20Hz (50ms) to prevent GC thrashing
        # under high load. The Brain does not need microsecond-fresh data.
        # C4+M11: throttle is now an injected parameter (default 0.0 =
        # unthrottled). The old test-only env sniff has been removed so
        # subprocesses/integration scripts no longer get the throttled path
        # by accident. The executor re-checks circuit state per attempt,
        # so a ≤50ms-stale snapshot cannot route into a just-opened circuit.
        now = now_mono()
        if (
            self._snapshot_min_interval_s > 0.0
            and self._cached_snapshot is not None
            and (float(now) - float(self._cached_snapshot.at)) < self._snapshot_min_interval_s
        ):
            return self._cached_snapshot

        circuit_snap = self._circuits.snapshot()
        routes = self._registry.all()
        snapshots = tuple(
            RouteSnapshot(
                route=r,
                state=self._projector.get(
                    r.key,
                    circuit_snap.get(r.key, _default_circuit()),
                ),
            )
            for r in routes
        )
        snap = _Snapshot(
            routes=snapshots,
            at=now,
            state_version=current_version,
        )

        self._cached_snapshot = snap
        self._cached_snapshot_version = current_version
        return snap


def _default_circuit() -> CircuitStatus:
    return CircuitStatus(
        state=CircuitState.CLOSED,
        open_until=None,
        reason=None,
        consecutive_opens=0,
        last_close_attempt=None,
    )
