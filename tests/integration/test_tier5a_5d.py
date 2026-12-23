"""
Integration tests for Tier 5 architectural fixes:

T5-D (PROBE priority demotion) and T5-A (BackgroundLoop thread separation
+ loop-bridge to the serving loop).

These exercise the actual production code paths rather than mocking them away.
"""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

from kernel.errors import ClassifiedError, ErrorClass
from kernel.types import WorkloadClass
from ops.background import BackgroundLoop
from orchestration.lifecycle import Lifecycle

# ---------------------------------------------------------------------------
# T5-D: PROBE priority demotion
# ---------------------------------------------------------------------------


def _make_lifecycle(bus_routes, has_capacity, budget_snapshot):
    """Build a Lifecycle with a fake state that answers budget/availability
    queries the way the PROBE-deferral check expects."""
    state = SimpleNamespace(
        bus=SimpleNamespace(
            snapshot=lambda: SimpleNamespace(routes=bus_routes),
        ),
        budgets=SimpleNamespace(
            has_capacity=lambda p: has_capacity,
            snapshot=lambda: budget_snapshot,
        ),
    )
    lc = Lifecycle(
        brain=SimpleNamespace(),
        state=state,
        executor=SimpleNamespace(),
        tokenizers=SimpleNamespace(),
    )
    return lc


def _bg_routes(providers):
    return [SimpleNamespace(route=SimpleNamespace(provider=p)) for p in providers]


class TestProbePriorityDemotion:
    def test_probe_deferred_when_saturated(self):
        lc = _make_lifecycle(
            bus_routes=_bg_routes(["prov"]),
            has_capacity=True,
            budget_snapshot={"prov": {"sem_capacity": 100, "sem_available": 5}},
        )
        req = SimpleNamespace(stream=False, workload=WorkloadClass.PROBE)
        assert lc._should_defer_probe(req) is True

    def test_probe_allowed_when_not_saturated(self):
        lc = _make_lifecycle(
            bus_routes=_bg_routes(["prov"]),
            has_capacity=True,
            budget_snapshot={"prov": {"sem_capacity": 100, "sem_available": 90}},
        )
        req = SimpleNamespace(stream=False, workload=WorkloadClass.PROBE)
        assert lc._should_defer_probe(req) is False

    def test_probe_deferred_when_no_provider_capacity(self):
        lc = _make_lifecycle(
            bus_routes=_bg_routes(["prov"]),
            has_capacity=False,
            budget_snapshot={"prov": {"sem_capacity": 100, "sem_available": 90}},
        )
        req = SimpleNamespace(stream=False, workload=WorkloadClass.PROBE)
        assert lc._should_defer_probe(req) is True

    def test_user_traffic_never_deferred(self):
        lc = _make_lifecycle(
            bus_routes=_bg_routes(["prov"]),
            has_capacity=True,
            budget_snapshot={"prov": {"sem_capacity": 100, "sem_available": 0}},
        )
        req = SimpleNamespace(stream=False, workload=WorkloadClass.CHAT)
        assert lc._should_defer_probe(req) is False

    async def test_serve_raises_rate_limited_for_deferred_probe(self):
        lc = _make_lifecycle(
            bus_routes=_bg_routes(["prov"]),
            has_capacity=True,
            budget_snapshot={"prov": {"sem_capacity": 100, "sem_available": 0}},
        )
        req = SimpleNamespace(stream=False, workload=WorkloadClass.PROBE)
        with pytest.raises(ClassifiedError) as exc:
            await lc.serve(req)
        assert exc.value.cls == ErrorClass.RATE_LIMITED


# ---------------------------------------------------------------------------
# T5-A: BackgroundLoop thread separation + loop-bridge
# ---------------------------------------------------------------------------


class TestBackgroundLoopSeparation:
    async def test_runs_on_separate_thread(self):
        bg = BackgroundLoop()
        await bg.start()
        try:
            main_thread = threading.current_thread()
            result: dict[str, threading.Thread] = {}

            async def _check():
                result["thread"] = threading.current_thread()

            bg.submit(_check(), name="thread-check")
            await asyncio.sleep(0.1)
            assert result.get("thread") is not None
            assert result["thread"] is not main_thread
        finally:
            await bg.stop()

    async def test_slow_task_does_not_block_serving(self):
        bg = BackgroundLoop()
        await bg.start()
        try:

            async def _slow():
                await asyncio.sleep(5.0)

            bg.submit(_slow(), name="slow")
            t0 = asyncio.get_event_loop().time()
            await asyncio.sleep(0.01)
            elapsed = asyncio.get_event_loop().time() - t0
            assert elapsed < 0.1
        finally:
            await bg.stop()

    async def test_loop_bridge_marshals_to_serving_loop(self):
        bg = BackgroundLoop()
        await bg.start()
        try:
            serving_loop = asyncio.get_running_loop()
            result: dict[str, object] = {}

            async def _background():
                result["bg_thread"] = threading.current_thread()

                async def _serving():
                    result["serving_thread"] = threading.current_thread()
                    result["serving_loop"] = asyncio.get_running_loop()

                await bg.run_on_serving_loop(_serving())

            bg.submit(_background(), name="bridge-test")
            await asyncio.sleep(0.2)
            assert result.get("bg_thread") is not None
            assert result.get("serving_thread") is not None
            assert result["bg_thread"] is not result["serving_thread"]
            assert result["serving_loop"] is serving_loop
        finally:
            await bg.stop()

    async def test_stop_cancels_pending_tasks(self):
        bg = BackgroundLoop()
        await bg.start()
        try:
            cancelled: list[bool] = []

            async def _long():
                try:
                    await asyncio.sleep(100.0)
                except asyncio.CancelledError:
                    cancelled.append(True)
                    raise

            bg.submit(_long(), name="long")
            await asyncio.sleep(0.1)
            await bg.stop()
            assert len(cancelled) == 1
        finally:
            await bg.stop()
