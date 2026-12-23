"""Runtime route deprecation: the serving path quarantines dead routes.

Covers the stale-catalog fix:
  - Registry.deprecate_route disables a route immediately.
  - Discovery reappear-cancel respects the runtime re-probe TTL.
  - Discovery absence supersedes the runtime marker -> hard removal.
  - BudgetService.report triggers deprecation (MODEL_GONE immediately,
    PROVIDER_BLOCKED after a consecutive-failure streak).
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from effects.discovery import ModelDiscovery
from kernel.clock import Monotonic, now_mono
from kernel.errors import ErrorClass
from kernel.identity import ModelName, ProviderName, RouteKey
from kernel.types import Capability
from state.budgets import _DEPRECATE_STREAK_THRESHOLD, BudgetService
from state.circuits import InMemoryCircuitRegistry
from state.keys import InMemoryKeyVault, ProviderKeyConfig
from state.rates import InMemoryRateLimiter, ProviderRateConfig
from state.routes import (
    _ABSENCE_THRESHOLD,
    _DEPRECATION_GRACE_S,
    _RUNTIME_REPROBE_S,
    CapabilitiesKB,
    InMemoryRouteRegistry,
    ProviderEntry,
    ProvidersConfig,
    _CapDefaults,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def registry() -> InMemoryRouteRegistry:
    providers_cfg = ProvidersConfig(
        providers={
            ProviderName("Cerebras"): ProviderEntry(
                name=ProviderName("Cerebras"),
                api_keys=("key_1",),
                rate_per_sec=15.0,
                burst=30,
                public=False,
            ),
        },
        keyed_models={
            ProviderName("Cerebras"): (ModelName("llama-3.1-8b"),),
        },
    )
    defaults = _CapDefaults(
        capabilities=Capability.parse(["CHAT"]),
        advertised_context=32000,
        honest_context=16000,
        adapter_name="openai_compat",
        iq=50,
        input_per_1m_usd=0.0,
        output_per_1m_usd=0.0,
    )
    caps = CapabilitiesKB(defaults=defaults, rules=[])
    return InMemoryRouteRegistry(providers_cfg, caps, MagicMock(spec=httpx.AsyncClient))


def _discovery_listing(*models: str) -> MagicMock:
    discovery = MagicMock(spec=ModelDiscovery)
    discovery.model_metadata = {}
    discovery.get_cached_models = MagicMock(return_value=None)
    discovery.discover = AsyncMock(
        return_value={
            ProviderName("Cerebras"): tuple(ModelName(m) for m in models),
        }
    )
    return discovery


class _StubLease:
    """Minimal Lease satisfying the protocol for report()."""

    def __init__(self, provider: ProviderName) -> None:
        self.provider = provider
        self.api_key = "k1"
        self.key_index = 0


@pytest.fixture
def budgets() -> BudgetService:
    provider = ProviderName("TestProv")
    keys = InMemoryKeyVault(
        {
            provider: ProviderKeyConfig(
                provider=provider,
                api_keys=("k1",),
                public=False,
            ),
        }
    )
    rates = InMemoryRateLimiter(
        {
            provider: ProviderRateConfig(
                provider=provider,
                rate_per_sec=100.0,
                burst=100,
            ),
        }
    )
    return BudgetService(keys, rates, InMemoryCircuitRegistry())


def _report(
    budgets: BudgetService,
    route: RouteKey,
    error: ErrorClass | None,
) -> None:
    budgets.report(
        _StubLease(ProviderName("TestProv")),
        route=route,
        succeeded=error is None,
        error=error,
        retry_after=None,
        telemetry=None,
        prompt_tokens=0,
        completion_tokens=0,
        at=now_mono(),
    )


# ---------------------------------------------------------------------------
# Registry: runtime deprecation
# ---------------------------------------------------------------------------


def test_deprecate_route_disables_route_immediately(registry) -> None:
    key = RouteKey("Cerebras/llama-3.1-8b")
    assert registry.get(key) is not None
    assert registry.get(key).enabled is True

    assert registry.deprecate_route(key, "test: model gone") is True
    assert registry.get(key).enabled is False

    # Second call is a no-op (already disabled).
    assert registry.deprecate_route(key, "test again") is False
    assert registry.get(key).enabled is False


@pytest.mark.asyncio
async def test_discovery_reappear_within_ttl_does_not_reenable(registry) -> None:
    key = RouteKey("Cerebras/llama-3.1-8b")
    registry.deprecate_route(key, "test")

    discovery = _discovery_listing("llama-3.1-8b")
    await registry.refresh(discovery)

    # Provider still lists the model, but the serving path proved it dead
    # within the TTL: the route must stay disabled.
    assert registry.get(key).enabled is False


@pytest.mark.asyncio
async def test_discovery_reappear_after_ttl_reprobes_route(registry) -> None:
    key = RouteKey("Cerebras/llama-3.1-8b")
    registry.deprecate_route(key, "test")

    # Age the runtime deprecation past the re-probe TTL.
    registry._runtime_deprecated[key] = Monotonic(
        float(registry._runtime_deprecated[key]) - (_RUNTIME_REPROBE_S + 1.0)
    )

    await registry.refresh(_discovery_listing("llama-3.1-8b"))

    # TTL elapsed and discovery lists the model: re-enabled for a probe.
    assert registry.get(key).enabled is True


@pytest.mark.asyncio
async def test_discovery_absence_hard_removes_runtime_deprecated_route(
    registry,
) -> None:
    key = RouteKey("Cerebras/llama-3.1-8b")
    registry.deprecate_route(key, "test")

    # Age past the discovery grace period so expiry applies as soon as the
    # absence machinery confirms the model is really gone.
    registry._deprecated_models[key] = Monotonic(
        float(registry._deprecated_models[key]) - (_DEPRECATION_GRACE_S + 1.0)
    )

    # Discovery now reports a different model: llama-3.1-8b goes absent.
    discovery = _discovery_listing("fresh-model")
    for _ in range(_ABSENCE_THRESHOLD):
        await registry.refresh(discovery)

    # Hard-removed from the catalog entirely, not merely disabled.
    assert registry.get(key) is None
    assert key not in registry._runtime_deprecated


# ---------------------------------------------------------------------------
# BudgetService: failure -> deprecation hook
# ---------------------------------------------------------------------------


def test_model_gone_deprecates_route_immediately(budgets) -> None:
    seen: list[RouteKey] = []
    budgets._on_route_permanent_failure = lambda key, reason: seen.append(key) or True

    route = RouteKey("TestProv/model-a")
    _report(budgets, route, ErrorClass.MODEL_GONE)

    assert seen == [route]


def test_provider_blocked_deprecates_after_streak(budgets) -> None:
    seen: list[RouteKey] = []
    budgets._on_route_permanent_failure = lambda key, reason: seen.append(key) or True

    route = RouteKey("TestProv/model-a")
    for _ in range(_DEPRECATE_STREAK_THRESHOLD - 1):
        _report(budgets, route, ErrorClass.PROVIDER_BLOCKED)
    assert seen == []  # streak not yet reached

    _report(budgets, route, ErrorClass.PROVIDER_BLOCKED)
    assert seen == [route]


def test_success_resets_fatal_streak(budgets) -> None:
    seen: list[RouteKey] = []
    budgets._on_route_permanent_failure = lambda key, reason: seen.append(key) or True

    route = RouteKey("TestProv/model-a")
    for _ in range(_DEPRECATE_STREAK_THRESHOLD - 1):
        _report(budgets, route, ErrorClass.PROVIDER_BLOCKED)
        _report(budgets, route, None)  # success resets the streak
    _report(budgets, route, ErrorClass.PROVIDER_BLOCKED)

    assert seen == []


def test_transient_errors_never_deprecate(budgets) -> None:
    seen: list[RouteKey] = []
    budgets._on_route_permanent_failure = lambda key, reason: seen.append(key) or True

    route = RouteKey("TestProv/model-a")
    for _ in range(10):
        _report(budgets, route, ErrorClass.TIMEOUT)
        _report(budgets, route, ErrorClass.RATE_LIMITED)
        _report(budgets, route, ErrorClass.UPSTREAM_5XX)

    assert seen == []


def test_callback_exception_never_breaks_serving(budgets) -> None:
    def _boom(key: RouteKey, reason: str) -> bool:
        raise RuntimeError("callback exploded")

    budgets._on_route_permanent_failure = _boom

    # Must not raise.
    _report(budgets, RouteKey("TestProv/model-a"), ErrorClass.MODEL_GONE)


def test_no_hook_is_a_noop(budgets) -> None:
    assert budgets._on_route_permanent_failure is None
    _report(budgets, RouteKey("TestProv/model-a"), ErrorClass.MODEL_GONE)
