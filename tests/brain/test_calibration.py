"""
Calibration tests.

Each test states a routing scenario in plain English and asserts the
Brain's selection matches expectation. These are the regression tests
that prevent silent quality regressions when weights change.

Format:
    GIVEN a snapshot containing routes X, Y, Z with specific properties
    WHEN a request of class K arrives
    THEN the top selected route MUST be R
    AND the second route MUST be from a different provider than R
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from brain.router import Brain
from kernel.clock import deadline_in, duration, now_mono
from kernel.identity import (
    DEFAULT_TENANT,
    ModelName,
    ProviderName,
    RouteKey,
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
    ResponseFormatText,
    Route,
    RouteSnapshot,
    RouteState,
    SamplingParams,
    Tool,
    ToolChoiceAuto,
    WorkloadClass,
)
from ops.settings import RoutingSettings, WorkloadSettings


def _route(
    provider,
    model,
    *,
    iq=50,
    latency=1.0,
    alpha=20,
    beta=5,
    cost_in=0.0,
    cost_out=0.0,
    caps=Capability.CHAT,
    ctx=16000,
    enabled=True,
):
    key = RouteKey(f"{provider}/{model}")
    r = Route(
        key=key,
        provider=ProviderName(provider),
        model=ModelName(model),
        capabilities=caps | Capability.STREAMING,
        advertised_context=ctx * 2,
        honest_context=ctx,
        adapter_name="openai_compat",
        iq_curated=iq,
        cost=CostModel(input_per_1m_usd=cost_in, output_per_1m_usd=cost_out),
        enabled=enabled,
    )
    s = RouteState(
        circuit=CircuitStatus(
            state=CircuitState.CLOSED,
            open_until=None,
            reason=None,
            consecutive_opens=0,
            last_close_attempt=None,
        ),
        success_posterior=BetaPosterior(alpha=alpha, beta=beta),
        latency_ewma_s=latency,
        latency_p95_s=latency * 1.5,
        last_event_at=now_mono(),
        iq_observed=None,
        iq_variance=None,
        workload_iq={},
        consecutive_failures=0,
    )
    return RouteSnapshot(route=r, state=s)


class _Snap:
    def __init__(self, routes, version=1):
        self.routes = tuple(routes)
        self.at = now_mono()
        self.state_version = version


def _req(
    *,
    text="hello",
    tools=(),
    response_format=None,
    max_tokens=512,
    workload=None,
    model=None,
    provider=None,
):
    return CanonicalRequest(
        id=new_request_id(),
        tenant=DEFAULT_TENANT,
        session=new_session_id(),
        received_at=now_mono(),
        deadline=deadline_in(duration(30)),
        system=Content.empty(),
        messages=(Message(role="user", content=Content.text(text)),),
        tools=tools,
        tool_choice=ToolChoiceAuto(),
        response_format=response_format or ResponseFormatText(),
        sampling=SamplingParams(max_tokens=max_tokens),
        stream=False,
        requested_model=ModelName(model) if model else None,
        requested_provider=ProviderName(provider) if provider else None,
        workload=workload,
        estimated_input_tokens=200,
        capability_requirement=Capability.CHAT,
    )


@pytest.fixture
def brain():
    return Brain.from_settings(
        RoutingSettings(pool_size=4, exploration_rate=0.0),
        WorkloadSettings(),
        seed=42,
    )


# -------------------------------------------------------------------- #
# Scenario 1: A higher-IQ route should win for CHAT, all else equal.
# -------------------------------------------------------------------- #
def test_chat_prefers_high_iq(brain):
    snap = _Snap(
        [
            _route("A", "smart", iq=85),
            _route("B", "dumb", iq=35),
        ]
    )
    decision = brain.select(_req(), snap, provider_availability={"A": 1, "B": 1})
    assert decision.selection.candidates[0].snapshot.route.provider == "A"


# -------------------------------------------------------------------- #
# Scenario 2: A reliable slow route should beat a fast unreliable route
# at CHAT default weights when reliability >> speed differential.
# -------------------------------------------------------------------- #
def test_chat_reliability_beats_flakiness(brain):
    snap = _Snap(
        [
            _route("A", "flaky-fast", iq=60, latency=0.3, alpha=2, beta=20),
            _route("B", "solid-slow", iq=60, latency=1.5, alpha=100, beta=1),
        ]
    )
    decision = brain.select(_req(), snap, provider_availability={"A": 1, "B": 1})
    assert decision.selection.candidates[0].snapshot.route.provider == "B"


# -------------------------------------------------------------------- #
# Scenario 3: For BULK workload, cost dominates and a free route wins
# even with somewhat lower IQ.
# -------------------------------------------------------------------- #
def test_bulk_prefers_free_route(brain):
    snap = _Snap(
        [
            _route("Expensive", "claude", iq=85, cost_in=15.0, cost_out=75.0),
            _route("Free", "open", iq=65, cost_in=0, cost_out=0),
        ]
    )
    decision = brain.select(
        _req(max_tokens=40_000), snap, provider_availability={"Expensive": 1, "Free": 1}
    )
    assert decision.workload == WorkloadClass.BULK
    assert decision.selection.candidates[0].snapshot.route.provider == "Free"


# -------------------------------------------------------------------- #
# Scenario 4: AGENT workload with tools — only TOOLS-capable routes
# are eligible.
# -------------------------------------------------------------------- #
def test_agent_filters_non_tool_routes(brain):
    snap = _Snap(
        [
            _route("A", "smart-no-tools", iq=85, caps=Capability.CHAT),
            _route("B", "tooly", iq=70, caps=Capability.CHAT | Capability.TOOLS),
        ]
    )
    req = _req(tools=(Tool(name="x", description="", parameters_json="{}"),), text="use the tool")
    req = replace(
        req,
        capability_requirement=Capability.CHAT | Capability.TOOLS,
    )
    decision = brain.select(req, snap, provider_availability={"A": 1, "B": 1})
    assert decision.workload == WorkloadClass.AGENT
    assert decision.selection.candidates[0].snapshot.route.provider == "B"


# -------------------------------------------------------------------- #
# Scenario 5: Pinned session for AGENT promotes the pinned route.
# -------------------------------------------------------------------- #
def test_agent_session_pin_honored(brain):
    snap = _Snap(
        [
            _route("A", "best", iq=85, caps=Capability.CHAT | Capability.TOOLS),
            _route("B", "pinned", iq=65, caps=Capability.CHAT | Capability.TOOLS),
        ]
    )
    req = _req(tools=(Tool(name="x", description="", parameters_json="{}"),))
    req = replace(
        req,
        capability_requirement=Capability.CHAT | Capability.TOOLS,
    )
    # Establish pin
    brain.record_outcome_for_session(
        req, RouteKey("B/pinned"), WorkloadClass.AGENT, succeeded=True, error=None
    )
    decision = brain.select(req, snap, provider_availability={"A": 1, "B": 1})
    assert decision.selection.candidates[0].snapshot.route.provider == "B"


# -------------------------------------------------------------------- #
# Scenario 6: Capability mismatch unpins immediately.
# -------------------------------------------------------------------- #
def test_capability_mismatch_unpins(brain):
    from kernel.errors import ErrorClass

    req = _req()
    brain.record_outcome_for_session(
        req, RouteKey("A/x"), WorkloadClass.AGENT, succeeded=True, error=None
    )
    brain.record_outcome_for_session(
        req,
        RouteKey("A/x"),
        WorkloadClass.AGENT,
        succeeded=False,
        error=ErrorClass.TOOL_UNSUPPORTED,
    )
    assert brain._sessions.pin_for(req.session, WorkloadClass.AGENT) is None


# -------------------------------------------------------------------- #
# Scenario 7: Fast path hit returns the same selection.
# -------------------------------------------------------------------- #
def test_fast_path_hits_after_warmup(brain):
    snap = _Snap([_route("A", "m1", iq=70), _route("B", "m2", iq=60)])
    req = _req()
    d1 = brain.select(req, snap, provider_availability={"A": 1, "B": 1})
    assert d1.fast_path_hit is False
    d2 = brain.select(req, snap, provider_availability={"A": 1, "B": 1})
    assert d2.fast_path_hit is True
    assert [c.snapshot.route.key for c in d1.selection.candidates] == [
        c.snapshot.route.key for c in d2.selection.candidates
    ]


# -------------------------------------------------------------------- #
# Scenario 8: State version bump invalidates fast path.
# -------------------------------------------------------------------- #
def test_state_version_invalidates_fast_path(brain):
    snap1 = _Snap([_route("A", "m1", iq=70), _route("B", "m2", iq=60)], version=1)
    snap2 = _Snap([_route("A", "m1", iq=70), _route("B", "m2", iq=60)], version=2)
    req = _req()
    brain.select(req, snap1, provider_availability={"A": 1, "B": 1})
    d2 = brain.select(req, snap2, provider_availability={"A": 1, "B": 1})
    assert d2.fast_path_hit is False


# -------------------------------------------------------------------- #
# Scenario 9: Top-2 always have distinct providers when possible.
# -------------------------------------------------------------------- #
def test_diversity_in_top_2(brain):
    snap = _Snap(
        [
            _route("A", "m1", iq=80),
            _route("A", "m2", iq=78),
            _route("A", "m3", iq=76),
            _route("B", "m4", iq=70),
        ]
    )
    decision = brain.select(_req(), snap, provider_availability={"A": 1, "B": 1})
    p0 = decision.selection.candidates[0].snapshot.route.provider
    p1 = decision.selection.candidates[1].snapshot.route.provider
    assert p0 != p1


# -------------------------------------------------------------------- #
# Scenario 10: Disabled route is excluded.
# -------------------------------------------------------------------- #
def test_disabled_route_excluded(brain):
    snap = _Snap(
        [
            _route("A", "good", iq=90, enabled=False),
            _route("B", "ok", iq=60),
        ]
    )
    decision = brain.select(_req(), snap, provider_availability={"A": 1, "B": 1})
    assert decision.selection.candidates[0].snapshot.route.provider == "B"


# -------------------------------------------------------------------- #
# Scenario 11: Tenant policy min_iq filter.
# -------------------------------------------------------------------- #
def test_tenant_min_iq_filter(brain):
    from state.tenants import TenantPolicy

    snap = _Snap(
        [
            _route("A", "smart", iq=85),
            _route("B", "dumb", iq=35),
        ]
    )
    policy = TenantPolicy(
        allowed_providers=None,
        blocked_providers=frozenset(),
        allowed_workloads=frozenset(WorkloadClass),
        min_iq=70,
        max_cost_per_request_usd=10,
        max_cost_per_day_usd=100,
        rpm_limit=None,
        tpm_limit=None,
        require_session_id=False,
        cache_scope="tenant",
        retention_days=1,
        audit_required=False,
    )
    decision = brain.select(
        _req(), snap, provider_availability={"A": 1, "B": 1}, tenant_policy=policy
    )
    keys = [c.snapshot.route.key for c in decision.selection.candidates]
    assert RouteKey("B/dumb") not in keys


# -------------------------------------------------------------------- #
# Scenario 12: Explicit provider request honored.
# -------------------------------------------------------------------- #
def test_explicit_provider_filter(brain):
    snap = _Snap(
        [
            _route("A", "m1", iq=80),
            _route("B", "m2", iq=60),
        ]
    )
    decision = brain.select(_req(provider="B"), snap, provider_availability={"A": 1, "B": 1})
    assert decision.selection.candidates[0].snapshot.route.provider == "B"
    assert all(c.snapshot.route.provider == "B" for c in decision.selection.candidates)


# -------------------------------------------------------------------- #
# Scenario 13: Context overflow filters routes.
# -------------------------------------------------------------------- #
def test_context_overflow_filter(brain):
    snap = _Snap(
        [
            _route("A", "tiny", iq=80, ctx=4000),
            _route("B", "big", iq=60, ctx=64000),
        ]
    )
    req = _req()
    req = replace(req, estimated_input_tokens=30_000)
    decision = brain.select(req, snap, provider_availability={"A": 1, "B": 1})
    keys = [c.snapshot.route.key for c in decision.selection.candidates]
    assert RouteKey("A/tiny") not in keys
    assert decision.selection.candidates[0].snapshot.route.provider == "B"


# -------------------------------------------------------------------- #
# Scenario 14: No viable routes raises.
# -------------------------------------------------------------------- #
def test_no_viable_routes_raises(brain):
    snap = _Snap([_route("A", "tiny", iq=80, ctx=4000)])
    req = _req()
    req = replace(req, estimated_input_tokens=30_000)
    with pytest.raises(Exception):
        brain.select(req, snap, provider_availability={"A": 1})


# -------------------------------------------------------------------- #
# Scenario 15: Exploration injects an off-top route.
# -------------------------------------------------------------------- #
def test_exploration_can_promote_underdog():
    brain = Brain.from_settings(
        RoutingSettings(pool_size=4, exploration_rate=1.0),
        WorkloadSettings(),
        seed=0,
    )
    snap = _Snap(
        [
            _route("A", "top", iq=85, alpha=100, beta=2),
            _route("B", "under", iq=50, alpha=2, beta=2),
        ]
    )
    fired = 0
    for s in range(50):
        brain._bandit.rng.seed(s)
        d = brain.select(_req(), snap, provider_availability={"A": 1, "B": 1})
        brain._fast_path.clear()
        if d.explored:
            fired += 1
    assert fired > 0


def test_explicit_model_without_provider(brain):
    snap = _Snap(
        [
            _route("A", "gpt-4o", iq=80),
            _route("B", "claude-3", iq=90),
        ]
    )
    decision = brain.select(_req(model="gpt-4o"), snap, provider_availability={"A": 1, "B": 1})
    assert decision.selection.candidates[0].snapshot.route.model == "gpt-4o"
    assert len(decision.selection.candidates) == 1
