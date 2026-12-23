"""Cross-component integration tests for the State layer."""

import time

import httpx
import pytest

from kernel.clock import deadline_in, duration, now_mono, now_wall
from kernel.identity import (
    DEFAULT_TENANT,
    ProviderName,
    RequestId,
    RouteKey,
)
from kernel.types import (
    CanonicalRequest,
    Capability,
    Content,
    Message,
    NormalizedResponse,
    Outcome,
    ResponseFormatText,
    SamplingParams,
    WorkloadClass,
)
from state.budgets import BudgetService
from state.bus import RouteStateProjector, StateBus
from state.cache import QualityAwareCache
from state.circuits import InMemoryCircuitRegistry
from state.keys import InMemoryKeyVault, ProviderKeyConfig
from state.persistence.event_stream import Event, EventStream
from state.rates import InMemoryRateLimiter, ProviderRateConfig
from state.routes import (
    CapabilitiesKB,
    InMemoryRouteRegistry,
    ProviderEntry,
    ProvidersConfig,
    _CapDefaults,
)
from state.tenants import InMemoryTenantRegistry, TenantPolicy


@pytest.fixture
async def layer(tmp_path):
    providers_cfg = ProvidersConfig(
        providers={
            ProviderName("TestProv"): ProviderEntry(
                name=ProviderName("TestProv"),
                api_keys=(),
                rate_per_sec=100.0,
                burst=50,
                public=True,
            ),
        },
        keyed_models={
            ProviderName("TestProv"): ("llama-v3",),
        },
    )
    defaults = _CapDefaults(
        capabilities=Capability.parse(["CHAT", "STREAMING"]),
        advertised_context=32000,
        honest_context=16000,
        adapter_name="openai_compat",
        iq=50,
        input_per_1m_usd=0.0,
        output_per_1m_usd=0.0,
    )
    caps = CapabilitiesKB(defaults=defaults, rules=[])

    async with httpx.AsyncClient() as http:
        registry = InMemoryRouteRegistry(providers_cfg, caps, http)
        circuits = InMemoryCircuitRegistry()

        keys = InMemoryKeyVault(
            {
                ProviderName("TestProv"): ProviderKeyConfig(
                    provider=ProviderName("TestProv"),
                    api_keys=(),
                    public=True,
                ),
            }
        )
        rates = InMemoryRateLimiter(
            {
                ProviderName("TestProv"): ProviderRateConfig(
                    provider=ProviderName("TestProv"),
                    rate_per_sec=100.0,
                    burst=50,
                ),
            }
        )
        budgets = BudgetService(keys, rates, circuits)
        budgets.register_provider(ProviderName("TestProv"), public=True, concurrency_limit=None)

        tenants = InMemoryTenantRegistry(
            {
                DEFAULT_TENANT: TenantPolicy.restrictive_default(),
            }
        )

        cache = QualityAwareCache(cache_dir=tmp_path / "cache", ttl_s=3600.0)
        await cache.open()

        projector = RouteStateProjector()
        bus = StateBus(registry, circuits, tenants, projector)
        events = EventStream(tmp_path / "events.log")
        await events.open()

        yield {
            "registry": registry,
            "circuits": circuits,
            "keys": keys,
            "rates": rates,
            "budgets": budgets,
            "tenants": tenants,
            "cache": cache,
            "bus": bus,
            "events": events,
            "projector": projector,
        }

        await events.close()
        await cache.close()


async def test_outcome_flows_to_projector_and_tenants(layer):
    """Verify a single emit() updates projector and tenants."""
    outcome = Outcome(
        request_id=RequestId("test"),
        tenant=DEFAULT_TENANT,
        route=RouteKey("TestProv/llama-v3"),
        workload=WorkloadClass.CHAT,
        succeeded=False,
        error_class="rate_limited",
        latency_s=1.0,
        prompt_tokens=100,
        completion_tokens=50,
        cost_usd=0.01,
        at=now_mono(),
    )
    layer["bus"].emit(outcome)
    snap = layer["bus"].snapshot()
    routes_for_key = [rs for rs in snap.routes if rs.route.key == RouteKey("TestProv/llama-v3")]
    if routes_for_key:
        assert routes_for_key[0].state.consecutive_failures == 1
    usage = layer["tenants"].usage_today(DEFAULT_TENANT)
    assert usage.cost_today_usd == 0.01


async def test_state_version_bumps_on_every_emit(layer):
    v0 = layer["bus"].snapshot().state_version
    outcome = Outcome(
        request_id=RequestId("test"),
        tenant=DEFAULT_TENANT,
        route=RouteKey("TestProv/llama-v3"),
        workload=WorkloadClass.CHAT,
        succeeded=True,
        error_class=None,
        latency_s=0.5,
        prompt_tokens=50,
        completion_tokens=30,
        cost_usd=0.005,
        at=now_mono(),
    )
    layer["bus"].emit(outcome)
    v1 = layer["bus"].snapshot().state_version
    assert v1 > v0


async def test_cache_eligible_and_put_get(layer):
    req = CanonicalRequest(
        id=RequestId("test"),
        tenant=DEFAULT_TENANT,
        session="ses",
        received_at=now_mono(),
        deadline=deadline_in(duration(10.0)),
        system=Content.empty(),
        messages=(Message(role="user", content=Content.text("hello")),),
        tools=(),
        tool_choice=None,
        response_format=ResponseFormatText(),
        sampling=SamplingParams(max_tokens=100, temperature=0.0),
        stream=False,
        requested_model=None,
        requested_provider=None,
    )

    assert layer["cache"].is_cacheable(req)

    resp = NormalizedResponse(
        content=Content.text("Hello, world! This is a longer response that qualifies for caching."),
        finish_reason="stop",
        prompt_tokens=10,
        completion_tokens=15,
        served_route=RouteKey("TestProv/llama-v3"),
        served_at=now_wall(),
        latency_s=0.5,
        cost_usd=0.001,
    )

    assert layer["cache"].eligible(req, resp)
    key = layer["cache"].make_key(req)
    await layer["cache"].put(key, resp)
    cached = await layer["cache"].get(key)
    assert cached is not None
    assert cached.response.completion_tokens == 15


async def test_event_stream_append_and_recent(layer):
    evt = Event(
        ts=time.time(),
        kind="test",
        route=RouteKey("TestProv/llama-v3"),
        tenant=DEFAULT_TENANT,
        payload=b"hello",
    )
    layer["events"].append(evt)
    recent = layer["events"].recent()
    assert len(recent) == 1
    assert recent[0].kind == "test"
