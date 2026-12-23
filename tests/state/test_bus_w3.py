"""Wave 3 — Bus/state hygiene (C4+M11, M6, H6)."""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator

import pytest

from kernel.clock import now_mono
from kernel.identity import (
    ModelName,
    ProviderName,
    RequestId,
    RouteKey,
    TenantId,
)
from kernel.types import (
    CircuitState,
    CircuitStatus,
    EvalOutcome,
    Outcome,
    Route,
    WorkloadClass,
)
from state.bus import RouteStateProjector, StateBus

# ---------------------------------------------------------------- fakes --


class _FakeRegistry:
    def __init__(self, routes: tuple[Route, ...] = ()) -> None:
        self._routes = {r.key: r for r in routes}
        self._version = 0

    def all(self) -> tuple[Route, ...]:
        return tuple(self._routes.values())

    def iter_routes(self) -> Iterator[Route]:
        return iter(self._routes.values())

    def version(self) -> int:
        return self._version

    def bump_version(self) -> None:
        self._version += 1


class _FakeCircuits:
    def snapshot(self) -> dict[RouteKey, CircuitStatus]:
        return {}

    def default(self) -> CircuitStatus:
        return CircuitStatus(
            state=CircuitState.CLOSED,
            open_until=None,
            reason=None,
            consecutive_opens=0,
            last_close_attempt=None,
        )


class _FakeTenants:
    def __init__(self) -> None:
        self.records: list[tuple[TenantId, float, int]] = []

    def record_usage(self, tenant: TenantId, cost_usd: float, tokens: int) -> None:
        self.records.append((tenant, cost_usd, tokens))


def _make_route(provider: str = "Groq", model: str = "llama-3.1-8b") -> Route:
    from kernel.identity import parse_route_key

    key = parse_route_key(f"{provider}/{model}")
    return SimpleNamespace(
        key=key,
        provider=ProviderName(provider),
        model=ModelName(model),
        iq_curated=70,
    )


def _outcome() -> Outcome:
    from kernel.identity import parse_route_key
    from kernel.types import Outcome as _O

    return _O(
        request_id=RequestId("r-1"),
        tenant=TenantId("default"),
        route=parse_route_key("Groq/llama-3.1-8b"),
        workload=WorkloadClass.CHAT,
        succeeded=True,
        error_class=None,
        latency_s=0.1,
        cost_usd=0.0,
        prompt_tokens=10,
        completion_tokens=20,
        bill_tenant=True,
        at=now_mono(),
    )


def _eval_outcome() -> EvalOutcome:
    from kernel.identity import parse_route_key

    return EvalOutcome(
        request_id=RequestId("e-1"),
        tenant=TenantId("default"),
        route=parse_route_key("Groq/llama-3.1-8b"),
        workload=WorkloadClass.CHAT,
        score=0.8,
        dimensions={},
        judge_route=parse_route_key("Groq/llama-3.1-8b"),
        cost_usd=0.0,
        source="eval_loop",
        at=now_mono(),
    )


def _build_bus(
    snapshot_min_interval_s: float = 0.0,
    routes: tuple[Route, ...] = (),
) -> StateBus:
    projector = RouteStateProjector(persist_path=None, observer=None)
    return StateBus(
        registry=_FakeRegistry(routes),
        circuits=_FakeCircuits(),
        tenants=_FakeTenants(),
        projector=projector,
        snapshot_min_interval_s=snapshot_min_interval_s,
    )


# -------------------------------------------------------------- C4 + M11 --


def test_snapshot_throttle_default_unthrottled() -> None:
    bus = _build_bus(snapshot_min_interval_s=0.0)
    s1 = bus.snapshot()
    s2 = bus.snapshot()
    # No throttle, but the version-cache fast path still kicks in.
    assert s1 is s2


def test_snapshot_throttle_injection_serves_cached_within_window() -> None:
    bus = _build_bus(
        snapshot_min_interval_s=0.05,
        routes=(_make_route(),),
    )
    s1 = bus.snapshot()
    bus.emit(_outcome())  # bumps _event_version
    # The version-cache short-circuit does NOT fire (state_version changed),
    # but the time-based throttle MUST reuse s1 because the wall-clock delta
    # is well under 50ms.
    s2 = bus.snapshot()
    assert s2 is s1


def test_snapshot_throttle_zero_always_rebuilds_when_version_changes() -> None:
    """With throttle=0.0 the version cache is the only short-circuit; on
    any version change the snapshot must be rebuilt."""
    bus = _build_bus(snapshot_min_interval_s=0.0, routes=(_make_route(),))
    s1 = bus.snapshot()
    bus.emit(_outcome())
    s2 = bus.snapshot()
    assert s2 is not s1
    assert s2.state_version != s1.state_version


def test_snapshot_no_longer_reads_PYTEST_CURRENT_TEST() -> None:
    """Grep audit: state/bus.py must not import os or read the env var."""
    import os

    src = (
        Path(__file__).resolve().parents[2].joinpath("state", "bus.py").read_text(encoding="utf-8")
    )
    assert "os.environ" not in src, "C4 root not eliminated"
    assert "PYTEST_CURRENT_TEST" not in src, "C4 root not eliminated"
    # the env var should be safe to set; the bus should NOT skip throttling
    os.environ["PYTEST_CURRENT_TEST"] = "test_x"
    try:
        bus = _build_bus(snapshot_min_interval_s=0.05, routes=(_make_route(),))
        s1 = bus.snapshot()
        bus.emit(_outcome())
        s2 = bus.snapshot()
        # The env var must NOT bypass the throttle.
        assert s2 is s1
    finally:
        os.environ.pop("PYTEST_CURRENT_TEST", None)


# ----------------------------------------------------------------- M6 ----


def test_persist_cadence_emit_at_1000_triggers_schedule(monkeypatch) -> None:
    bus = _build_bus()
    calls: list[int] = []
    monkeypatch.setattr(bus, "_schedule_persist", lambda: calls.append(1))
    # 1000 emits → exactly one persist
    for _ in range(1000):
        bus.emit(_outcome())
    assert len(calls) == 1
    # 999 more → still one
    for _ in range(999):
        bus.emit(_outcome())
    assert len(calls) == 1
    # 2000th → second persist
    bus.emit(_outcome())
    assert len(calls) == 2


def test_persist_cadence_emit_eval_at_1000_triggers_schedule(monkeypatch) -> None:
    bus = _build_bus()
    calls: list[int] = []
    monkeypatch.setattr(bus, "_schedule_persist", lambda: calls.append(1))
    for _ in range(1000):
        bus.emit_eval(_eval_outcome())
    assert len(calls) == 1


def test_persist_cadence_mixed_emit_and_emit_eval(monkeypatch) -> None:
    bus = _build_bus()
    calls: list[int] = []
    monkeypatch.setattr(bus, "_schedule_persist", lambda: calls.append(1))
    # 500 emits + 500 eval emits = 1000 → persist once
    for _ in range(500):
        bus.emit(_outcome())
        bus.emit_eval(_eval_outcome())
    assert len(calls) == 1


# ----------------------------------------------------------------- H6 ----


def test_schedule_persist_uses_main_loop_when_called_off_loop() -> None:
    """When emit() runs on a worker thread (no running loop), persist must
    be marshalled to the captured main loop via call_soon_threadsafe."""
    bus = _build_bus()
    # Simulate the construction-time capture
    main_loop = asyncio.new_event_loop()
    try:
        bus._main_loop = main_loop
        seen: list[asyncio.Handle] = []

        def fake_call_soon_threadsafe(cb, *args):
            seen.append(cb)
            # schedule on the loop for cleanup
            main_loop.call_soon(cb, *args)

        main_loop.call_soon_threadsafe = fake_call_soon_threadsafe  # type: ignore[attr-defined]

        # Drive the loop a tick so call_soon runs
        async def _drive():
            await asyncio.sleep(0)

        with contextlib.suppress(RuntimeError):
            bus._schedule_persist()
        # Either we re-entered (seen has an entry) or we have no loop —
        # the deterministic path is: call_soon_threadsafe was used.
        assert seen, "expected marshal to main loop via call_soon_threadsafe"
        main_loop.run_until_complete(_drive())
    finally:
        main_loop.close()


@pytest.mark.asyncio
async def test_schedule_persist_drops_if_busy() -> None:
    """H6 keeps the drop-if-busy contract: a second schedule while the
    first is in-flight is a no-op (the in-flight task will run)."""
    bus = _build_bus()
    # Inject a fake in-flight task that is not done
    fake_task = asyncio.create_task(asyncio.sleep(0.01))
    bus._persist_task = fake_task
    called = False

    real = bus._projector.persist

    def _spy(*a, **kw):
        nonlocal called
        called = True
        return real(*a, **kw)

    bus._projector.persist = _spy  # type: ignore[assignment]
    bus._schedule_persist()
    # Drop-if-busy: the spy must NOT have been invoked because a task is pending.
    assert not called
    await fake_task
