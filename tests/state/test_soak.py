"""Soak tests for the State layer.

Marked with @pytest.mark.soak to distinguish from fast unit tests.
Run with: pytest tests/state/test_soak.py -m soak --timeout=120
"""

import time

import pytest

from kernel.clock import now_mono
from kernel.identity import DEFAULT_TENANT, ModelName, ProviderName, RequestId, RouteKey
from kernel.types import Capability, CostModel, Outcome, Route, WorkloadClass
from state.bus import RouteStateProjector, StateBus
from state.circuits import InMemoryCircuitRegistry
from state.routes import InMemoryRouteRegistry
from state.tenants import InMemoryTenantRegistry

pytestmark = pytest.mark.soak


def _make_outcome(route: RouteKey, succeeded: bool) -> Outcome:
    return Outcome(
        request_id=RequestId("soak"),
        tenant=DEFAULT_TENANT,
        route=route,
        workload=WorkloadClass.CHAT,
        succeeded=succeeded,
        error_class=None if succeeded else "timeout",
        latency_s=0.5,
        prompt_tokens=100,
        completion_tokens=50,
        cost_usd=0.005,
        at=now_mono(),
    )


@pytest.fixture
def soak_bus():
    circuits = InMemoryCircuitRegistry()
    tenants = InMemoryTenantRegistry({})
    projector = RouteStateProjector()
    registry = InMemoryRouteRegistry.__new__(InMemoryRouteRegistry)
    registry._routes = {
        RouteKey("p/m0"): Route(
            key=RouteKey("p/m0"),
            provider=ProviderName("p"),
            model=ModelName("m0"),
            capabilities=Capability.CHAT,
            advertised_context=32000,
            honest_context=16000,
            adapter_name="openai_compat",
            iq_curated=50,
            cost=CostModel.free(),
        )
    }
    registry._version = 0
    registry._subscribers = []
    bus = StateBus(registry, circuits, tenants, projector)
    return bus, projector


async def test_10k_outcomes_no_crash(soak_bus):
    """The bus + projector + circuits must keep up at high rate."""
    bus, _projector = soak_bus
    total = 10_000
    start = time.monotonic()
    for i in range(total):
        route = RouteKey(f"p/m{i % 20}")
        outcome = _make_outcome(route, succeeded=(i % 3 != 0))
        bus.emit(outcome)
    elapsed = time.monotonic() - start
    assert elapsed < 10.0  # 10k emits in under 10s is the baseline
    # Verify projector state is correct
    snap = bus.snapshot()
    assert any(r.state.success_posterior.alpha > 100 for r in snap.routes)
