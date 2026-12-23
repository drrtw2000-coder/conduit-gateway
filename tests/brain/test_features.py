from dataclasses import replace

from brain.scoring.features import (
    FeatureContext,
    IQNormalizer,
    availability_feature,
    cost_feature,
    freshness_feature,
    prompt_cache_feature,
    quality_feature,
    reliability_feature,
    session_affinity_feature,
    speed_feature,
)
from kernel.clock import now_mono
from kernel.identity import RouteKey, parse_route_key
from kernel.types import (
    BetaPosterior,
    Capability,
    CircuitState,
    CircuitStatus,
    CostModel,
    Route,
    RouteSnapshot,
    RouteState,
    WorkloadClass,
)


def make_snapshot(
    *, iq=50, latency=1.0, alpha=10, beta=10, cost_in=1.0, cost_out=2.0, provider="X", model="m"
):
    key = RouteKey(f"{provider}/{model}")
    p, m = parse_route_key(key)
    route = Route(
        key=key,
        provider=p,
        model=m,
        capabilities=Capability.CHAT,
        advertised_context=32000,
        honest_context=16000,
        adapter_name="openai_compat",
        iq_curated=iq,
        cost=CostModel(input_per_1m_usd=cost_in, output_per_1m_usd=cost_out),
    )
    state = RouteState(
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
    return RouteSnapshot(route=route, state=state)


def make_ctx(snapshots, *, prompt_cache_hits=frozenset(), session_hits=None):
    return FeatureContext(
        workload=WorkloadClass.CHAT,
        estimated_input_tokens=1000,
        estimated_output_tokens=500,
        provider_availability={"X": 1.0},
        prompt_cache_hits=prompt_cache_hits,
        session_recent_successes=session_hits or {},
        now=now_mono(),
        iq_normalizer=IQNormalizer(snapshots, WorkloadClass.CHAT),
    )


def test_quality_z_score_above_mean_positive():
    snaps = [make_snapshot(iq=50), make_snapshot(iq=70), make_snapshot(iq=30)]
    ctx = make_ctx(snaps)
    assert quality_feature(snaps[1], ctx) > 0
    assert quality_feature(snaps[2], ctx) < 0
    assert abs(quality_feature(snaps[0], ctx)) < 0.1


def test_speed_feature_monotonic_in_latency():
    fast = make_snapshot(latency=0.1)
    slow = make_snapshot(latency=5.0)
    ctx = make_ctx([fast, slow])
    assert speed_feature(fast, ctx) > speed_feature(slow, ctx)


def test_reliability_increases_with_alpha():
    weak = make_snapshot(alpha=2, beta=8)
    strong = make_snapshot(alpha=20, beta=2)
    ctx = make_ctx([weak, strong])
    assert reliability_feature(strong, ctx) > reliability_feature(weak, ctx)


def test_cost_feature_free_is_max():
    free = make_snapshot(cost_in=0, cost_out=0, model="free")
    paid = make_snapshot(cost_in=10, cost_out=30, model="paid")
    ctx = make_ctx([free, paid])
    assert cost_feature(free, ctx) == 3.0
    assert cost_feature(paid, ctx) < 0


def test_availability_log_scaled():
    s = make_snapshot()
    ctx = make_ctx([s])
    ctx2 = replace(ctx, provider_availability={"X": 0.1})
    assert availability_feature(s, ctx) > availability_feature(s, ctx2)


def test_prompt_cache_hits_bonus():
    s = make_snapshot()
    ctx = make_ctx([s], prompt_cache_hits=frozenset({str(s.route.key)}))
    assert prompt_cache_feature(s, ctx) == 1.0


def test_session_affinity_log_scaled():
    s = make_snapshot()
    ctx_none = make_ctx([s])
    ctx_some = make_ctx([s], session_hits={str(s.route.key): 5})
    assert session_affinity_feature(s, ctx_some) > session_affinity_feature(s, ctx_none)


def test_features_bounded():
    """Property: every feature output is within [-3.5, +3.5]."""
    extremes = [
        make_snapshot(iq=0, latency=100, alpha=1, beta=1000, cost_in=1000, cost_out=10000),
        make_snapshot(iq=100, latency=0.01, alpha=1000, beta=1, cost_in=0.0001, cost_out=0.0001),
    ]
    ctx = make_ctx(extremes)
    for s in extremes:
        for fn in (
            quality_feature,
            speed_feature,
            reliability_feature,
            cost_feature,
            availability_feature,
            freshness_feature,
        ):
            v = fn(s, ctx)
            assert -3.5 <= v <= 3.5
