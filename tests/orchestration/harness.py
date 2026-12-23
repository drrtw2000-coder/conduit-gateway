"""
Test harness for orchestration integration tests.

Provides a pluggable FakeAdapter-based Lifecycle for tests. Each test
gets a fresh harness via a pytest fixture.
"""

from __future__ import annotations

import asyncio
import random
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pytest

from brain.bandit import BanditSampler
from brain.fastpath import FastPathCache
from brain.router import Brain
from brain.scoring.scorer import ScoredCandidate, Scorer
from brain.selector import Selection
from brain.sessions import SessionTracker
from effects.adapters.registry import AdapterRegistry
from kernel.clock import Monotonic, now_mono
from kernel.identity import (
    ModelName,
    ProviderName,
    TenantId,
    make_route_key,
    new_request_id,
    new_session_id,
)
from kernel.types import (
    BetaPosterior,
    CanonicalRequest,
    Capability,
    CircuitState,
    CircuitStatus,
    Content,
    CostModel,
    Message,
    ResponseFormatJsonObject,
    ResponseFormatJsonSchema,
    ResponseFormatText,
    Route,
    RouteSnapshot,
    RouteState,
    SamplingParams,
    ToolChoiceAuto,
    WorkloadClass,
)
from ops.settings import RoutingSettings, WorkloadWeights
from orchestration.degradation.pipeline import DegradationPipeline
from orchestration.executor import Executor
from orchestration.lifecycle import Lifecycle
from orchestration.stream_mux import make_stream_mux_factory
from orchestration.tokenize.registry import TokenizerRegistry
from state.budgets import BudgetService
from state.bus import RouteStateProjector, StateBus
from state.cache import QualityAwareCache
from state.circuits import InMemoryCircuitRegistry
from state.keys import InMemoryKeyVault, ProviderKeyConfig, _Key
from state.rates import (
    InMemoryRateLimiter,
    ProviderLimits,
    ProviderRateConfig,
    _Bucket,
    _LimitTracker,
)
from state.routes import (
    CapabilitiesKB,
    InMemoryRouteRegistry,
    ProvidersConfig,
)
from state.tenants import InMemoryTenantRegistry
from state.wire import StateLayer
from tests.orchestration.fakes import FakeAdapter


@pytest.fixture
def harness():
    """Yield a Harness for each test. Cleans up temp dir on exit."""
    with Harness.create() as h:
        yield h


class Harness:
    """
    Aggregates all fake/mock components for a test.

    Usage:
        with Harness.create() as h:
            h.add_route(make_route("A", "m1"))
            h.fake_adapter.script(route_key, _Script(...))
            result = await h.lifecycle.serve(make_request("hi"))
    """

    def __init__(self):
        self.fake_adapter = FakeAdapter()
        self.state: StateLayer | None = None
        self.lifecycle: Lifecycle | None = None
        self._routes: list[Route] = []
        self._tmpdir: TemporaryDirectory | None = None

    @classmethod
    def create(cls) -> "Harness":
        h = cls()
        h._tmpdir = TemporaryDirectory()
        h._setup_state()
        h._setup_lifecycle()
        return h

    def add_route(self, route: Route) -> None:
        self._routes.append(route)
        if self.state is not None:
            self.state.registry._routes[route.key] = route
            prov = str(route.provider)
            prov_name = ProviderName(prov)
            if prov not in self.state.keys._providers:
                self.state.keys._providers[prov] = [
                    _Key(api_key=f"sk-test-{prov.lower()}", index=0),
                ]
                self.state.keys._cursor[prov] = 0
                self.state.keys._public[prov] = False
            if prov not in self.state.budgets._semaphores:
                self.state.budgets.register_provider(prov_name, public=False)
            if prov not in self.state.rates._buckets:
                now_s = time.time()
                self.state.rates._buckets[prov] = _Bucket(
                    rate=1_000_000.0,
                    burst=1_000_000,
                    tokens=1_000_000.0,
                    last_refill=now_s,
                    lock=asyncio.Lock(),
                )
                self.state.rates._trackers[prov] = _LimitTracker(limits=ProviderLimits())
                self.state.rates._group_by_provider[prov_name] = prov
        self._setup_lifecycle()

    def close(self) -> None:
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def __enter__(self) -> "Harness":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _setup_state(self) -> None:
        cache_dir = Path(self._tmpdir.name) / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

        key_config = {
            "TestProvider": ProviderKeyConfig(
                provider="TestProvider",
                api_keys=["sk-test-1"],
                public=False,
            ),
        }
        keys = InMemoryKeyVault(key_config)
        rate_config = {
            "TestProvider": ProviderRateConfig(
                provider="TestProvider",
                rate_per_sec=1_000_000.0,
                burst=1_000_000,
                limits=ProviderLimits(),
            ),
        }
        rates = InMemoryRateLimiter(rate_config)
        circuits = InMemoryCircuitRegistry()
        budgets = BudgetService(keys, rates, circuits)
        budgets.register_provider(ProviderName("TestProvider"), public=False)

        tenants = InMemoryTenantRegistry({})
        cache = QualityAwareCache(cache_dir=cache_dir, ttl_s=3600.0, max_disk_bytes=0)
        projector = RouteStateProjector()
        capabilities_path = Path(self._tmpdir.name) / "capabilities.yaml"
        capabilities_path.write_text(
            "defaults:\n"
            "  capabilities: [CHAT, STREAMING, TOOLS, JSON_MODE]\n"
            "  advertised_context: 128000\n"
            "  honest_context: 128000\n"
            "  adapter: fake\n"
            "  iq: 80\n"
            "  input_per_1m_usd: 1.0\n"
            "  output_per_1m_usd: 3.0\n",
            encoding="utf-8",
        )
        registry = InMemoryRouteRegistry(
            ProvidersConfig(providers={}, keyed_models={}),
            CapabilitiesKB.load(capabilities_path),
            http=httpx.AsyncClient(),
        )
        bus = StateBus(registry, circuits, tenants, projector)

        self.state = StateLayer(
            registry=registry,
            circuits=circuits,
            keys=keys,
            rates=rates,
            budgets=budgets,
            tenants=tenants,
            cache=cache,
            bus=bus,
            events=None,
            projector=projector,
        )

    def _setup_lifecycle(self) -> None:
        routing = RoutingSettings(
            pool_size=8,
            fast_path_size=100,
            deadline_default_s=60.0,
        )
        rng = random.Random(42)
        bandit = BanditSampler(exploration_rate=0.0, rng=rng)
        brain = Brain(
            scorer=Scorer({w: WorkloadWeights() for w in WorkloadClass}),
            bandit=bandit,
            sessions=SessionTracker(),
            fast_path=FastPathCache(capacity=100),
            routing=routing,
        )

        tokenizers = TokenizerRegistry()
        degradation = DegradationPipeline()
        stream_mux_factory = make_stream_mux_factory(strip_thinking=True)
        adapter_registry = AdapterRegistry(
            http=httpx.AsyncClient(),
            openai_compat_providers={},
        )

        adapter_registry._adapters["fake"] = self.fake_adapter

        executor = Executor(
            adapters=adapter_registry,
            state=self.state,
            degradation=degradation,
            stream_mux_factory=stream_mux_factory,
            hedge_enabled=True,
            ttft_multiplier=2.0,
            ttft_max_s=5.0,
            # P8/H1: harness routes carry non-zero cost models; the cap has
            # its own dedicated tests (test_hedge_cap.py), so strategy tests
            # run with the cost cap disabled.
            max_hedge_cost_usd=0.0,
            hedge_blocked_workloads=frozenset(),
        )

        self.lifecycle = Lifecycle(
            brain=brain,
            state=self.state,
            executor=executor,
            tokenizers=tokenizers,
        )


def make_route(
    provider: str,
    model: str,
    *,
    caps: Capability = (
        Capability.CHAT | Capability.STREAMING | Capability.TOOLS | Capability.JSON_MODE
    ),
    latency_ewma: float = 0.1,
    iq: int = 80,
) -> Route:
    """Create a route for testing."""
    return Route(
        key=make_route_key(provider, model),
        provider=ProviderName(provider),
        model=ModelName(model),
        capabilities=caps,
        advertised_context=128_000,
        honest_context=128_000,
        adapter_name="fake",
        iq_curated=iq,
        cost=CostModel(input_per_1m_usd=1.0, output_per_1m_usd=3.0),
        enabled=True,
    )


def make_request(
    text: str,
    *,
    stream: bool = False,
    temperature: float = 0.7,
    json_object: bool = False,
    json_schema: bool = False,
) -> CanonicalRequest:
    """Create a canonical request for testing."""
    rf: ResponseFormatText | ResponseFormatJsonObject | ResponseFormatJsonSchema = (
        ResponseFormatText()
    )
    if json_object:
        rf = ResponseFormatJsonObject()
    if json_schema:
        rf = ResponseFormatJsonSchema(
            name="test",
            schema_json='{"type": "object", "required": ["answer"]}',
        )

    return CanonicalRequest(
        id=new_request_id(),
        tenant=TenantId("default"),
        session=new_session_id(),
        received_at=now_mono(),
        deadline=Monotonic(float(now_mono()) + 30.0),
        system=Content.empty(),
        messages=(Message(role="user", content=Content.text(text)),),
        tools=(),
        tool_choice=ToolChoiceAuto(),
        response_format=rf,
        sampling=SamplingParams(max_tokens=100, temperature=temperature),
        stream=stream,
        requested_model=None,
        requested_provider=None,
    )


def make_selection(routes: list[Route]) -> Selection:
    """Create a Selection from a list of Route objects for testing."""
    candidates = []
    for r in routes:
        snap = RouteSnapshot(
            route=r,
            state=RouteState(
                circuit=CircuitStatus(
                    state=CircuitState.CLOSED,
                    open_until=None,
                    reason=None,
                    consecutive_opens=0,
                    last_close_attempt=None,
                ),
                success_posterior=BetaPosterior.prior(),
                latency_ewma_s=0.1,
                latency_p95_s=0.2,
                last_event_at=None,
                iq_observed=80.0,
                iq_variance=None,
                workload_iq={},
                consecutive_failures=0,
            ),
        )
        candidates.append(ScoredCandidate(snapshot=snap, score=1.0, features=None))
    return Selection(candidates=tuple(candidates), state_version=1)
