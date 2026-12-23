# tests/integration/test_tier3_fixes.py

import asyncio
import time

from kernel.clock import Monotonic, WallTime, deadline_in, duration, now_mono
from kernel.identity import (
    ModelName,
    ProviderName,
    RouteKey,
    TenantId,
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
    NormalizedResponse,
    ResponseFormatText,
    Route,
    RouteSnapshot,
    RouteState,
    SamplingParams,
    TextPart,
    ToolChoiceAuto,
    WorkloadClass,
)


class TestJudgeRouteCapture:
    """T3-A: judge_route is captured from the actual served route."""

    def test_judge_result_has_judge_route(self):
        from effects.learning.judge import JudgeResult

        result = JudgeResult(
            score=0.85,
            dimensions={"accuracy": 0.9},
            reasoning="good",
            cost_usd=0.001,
            judge_route=RouteKey("Anthropic/claude-sonnet-4-20250514"),
        )
        assert result.judge_route == RouteKey("Anthropic/claude-sonnet-4-20250514")

    def test_compare_result_has_judge_route(self):
        from effects.learning.judge import CompareResult

        result = CompareResult(
            winner="primary",
            primary_score=0.9,
            shadow_score=0.7,
            reasoning="primary better",
            cost_usd=0.002,
            judge_route=RouteKey("Groq/llama-3.3-70b-versatile"),
        )
        assert result.judge_route == RouteKey("Groq/llama-3.3-70b-versatile")


class TestFreshnessConfig:
    """T3-B: freshness_feature uses per-workload config."""

    def _snapshot(self, stale_seconds: float) -> RouteSnapshot:
        now = now_mono()
        stale_time = Monotonic(float(now) - stale_seconds)
        route = Route(
            key=RouteKey("A/m1"),
            provider=ProviderName("A"),
            model=ModelName("m1"),
            capabilities=Capability.CHAT,
            advertised_context=32000,
            honest_context=16000,
            adapter_name="openai_compat",
            iq_curated=50,
            cost=CostModel.free(),
        )
        state = RouteState(
            circuit=CircuitStatus(
                state=CircuitState.CLOSED,
                open_until=None,
                reason=None,
                consecutive_opens=0,
                last_close_attempt=None,
            ),
            success_posterior=BetaPosterior.prior(),
            latency_ewma_s=1.0,
            latency_p95_s=1.0,
            last_event_at=stale_time,
            iq_observed=None,
            iq_variance=None,
            workload_iq={},
            consecutive_failures=0,
        )
        return RouteSnapshot(route=route, state=state)

    def test_default_freshness_matches_old_behavior(self):
        from brain.scoring.features import FeatureContext, IQNormalizer, freshness_feature

        snap = self._snapshot(600.0)
        ctx = FeatureContext(
            workload=WorkloadClass.CHAT,
            estimated_input_tokens=100,
            estimated_output_tokens=50,
            provider_availability={"A": 1.0},
            prompt_cache_hits=frozenset(),
            session_recent_successes={},
            now=now_mono(),
            iq_normalizer=IQNormalizer([snap], WorkloadClass.CHAT),
            freshness_grace_s=60.0,
            freshness_decay_s=840.0,
        )

        val = freshness_feature(snap, ctx)
        # age=600, grace=60, decay=840 -> -(600-60)/840 = -0.643
        assert -0.7 < val < -0.6

    def test_agent_faster_decay(self):
        from brain.scoring.features import FeatureContext, IQNormalizer, freshness_feature

        snap = self._snapshot(200.0)

        # Agent: grace=30, decay=300 -> -(200-30)/300 = -0.567
        ctx_agent = FeatureContext(
            workload=WorkloadClass.AGENT,
            estimated_input_tokens=100,
            estimated_output_tokens=50,
            provider_availability={"A": 1.0},
            prompt_cache_hits=frozenset(),
            session_recent_successes={},
            now=now_mono(),
            iq_normalizer=IQNormalizer([snap], WorkloadClass.AGENT),
            freshness_grace_s=30.0,
            freshness_decay_s=300.0,
        )
        val_agent = freshness_feature(snap, ctx_agent)

        # Bulk: grace=120, decay=1800 -> -(200-120)/1800 = -0.044
        ctx_bulk = FeatureContext(
            workload=WorkloadClass.BULK,
            estimated_input_tokens=100,
            estimated_output_tokens=50,
            provider_availability={"A": 1.0},
            prompt_cache_hits=frozenset(),
            session_recent_successes={},
            now=now_mono(),
            iq_normalizer=IQNormalizer([snap], WorkloadClass.BULK),
            freshness_grace_s=120.0,
            freshness_decay_s=1800.0,
        )
        val_bulk = freshness_feature(snap, ctx_bulk)

        # Agent penalizes staleness more than bulk
        assert val_agent < val_bulk


class TestOverrideStoreConcurrency:
    """T3-C: OverrideStore serializes concurrent mutations."""

    async def test_concurrent_grants_both_applied(self, tmp_path):
        from state.overrides import OverrideStore

        store = OverrideStore(tmp_path / "overrides.yaml")
        route = RouteKey("A/m1")

        # Simulate concurrent grants
        results = await asyncio.gather(
            store.grant(route, Capability.TOOLS),
            store.grant(route, Capability.JSON_MODE),
        )

        # Both capabilities should be present
        final = store.get(route)
        assert final is not None
        assert (final.add & Capability.TOOLS) == Capability.TOOLS
        assert (final.add & Capability.JSON_MODE) == Capability.JSON_MODE


class TestHedgeLoserCacheFill:
    """T3-D: Hedge loser responses are cacheable + eligible."""

    async def test_cache_fill_writes_entry(self, tmp_path):
        from state.cache import QualityAwareCache

        cache = QualityAwareCache(cache_dir=tmp_path, ttl_s=3600.0)
        await cache.open()

        req = CanonicalRequest(
            id=new_request_id(),
            tenant=TenantId("default"),
            session=new_session_id(),
            received_at=now_mono(),
            deadline=deadline_in(duration(30.0)),
            system=Content.empty(),
            messages=(Message(role="user", content=Content.text("test")),),
            tools=(),
            tool_choice=ToolChoiceAuto(),
            response_format=ResponseFormatText(),
            sampling=SamplingParams(max_tokens=100, temperature=0.0),
            stream=False,
            requested_model=None,
            requested_provider=None,
        )

        resp = NormalizedResponse(
            content=Content(parts=(TextPart(text="the hedge loser cached response body"),)),
            finish_reason="stop",
            prompt_tokens=10,
            completion_tokens=5,
            served_route=RouteKey("B/m2"),
            served_at=WallTime(time.time()),
            latency_s=0.5,
            cost_usd=0.001,
        )

        assert cache.is_cacheable(req)
        assert cache.eligible(req, resp)

        key = cache.make_key(req)
        await cache.put(key, resp)

        entry = await cache.get(key)
        assert entry is not None
        assert entry.response.content.text_only() == "the hedge loser cached response body"

        await cache.close()


class TestPromptCacheTracker:
    """T3-E: Prompt cache tracker records and retrieves hits."""

    def test_record_and_retrieve(self):
        from brain.prompt_cache import PromptCacheTracker

        tracker = PromptCacheTracker()
        tenant = TenantId("default")
        prefix = PromptCacheTracker.prefix_hash("You are helpful.", "Hello")
        route = RouteKey("Anthropic/claude-sonnet-4-20250514")

        # Initially no hits
        assert tracker.hits_for(tenant, prefix) == frozenset()

        # Record a hit
        tracker.record(tenant, prefix, route)

        # Now should return the route
        hits = tracker.hits_for(tenant, prefix)
        assert str(route) in hits

    def test_ttl_expiry(self):
        from brain.prompt_cache import PromptCacheTracker

        tracker = PromptCacheTracker(ttl_s=0.01)  # 10ms TTL
        tenant = TenantId("default")
        prefix = PromptCacheTracker.prefix_hash("system", "user")
        route = RouteKey("A/m1")

        tracker.record(tenant, prefix, route)
        assert len(tracker.hits_for(tenant, prefix)) == 1

        time.sleep(0.02)  # Wait for TTL to expire
        assert len(tracker.hits_for(tenant, prefix)) == 0

    def test_lru_eviction(self):
        from brain.prompt_cache import PromptCacheTracker

        tracker = PromptCacheTracker(max_entries=2)
        tenant = TenantId("default")

        p1 = PromptCacheTracker.prefix_hash("s1", "m1")
        p2 = PromptCacheTracker.prefix_hash("s2", "m2")
        p3 = PromptCacheTracker.prefix_hash("s3", "m3")

        tracker.record(tenant, p1, RouteKey("A/m1"))
        tracker.record(tenant, p2, RouteKey("A/m2"))
        tracker.record(tenant, p3, RouteKey("A/m3"))  # evicts p1

        assert len(tracker.hits_for(tenant, p1)) == 0
        assert len(tracker.hits_for(tenant, p2)) == 1
        assert len(tracker.hits_for(tenant, p3)) == 1

    def test_feature_returns_1_on_hit(self):
        from brain.scoring.features import FeatureContext, IQNormalizer, prompt_cache_feature

        route = Route(
            key=RouteKey("A/m1"),
            provider=ProviderName("A"),
            model=ModelName("m1"),
            capabilities=Capability.CHAT,
            advertised_context=32000,
            honest_context=16000,
            adapter_name="openai_compat",
            iq_curated=50,
            cost=CostModel.free(),
        )
        state = RouteState(
            circuit=CircuitStatus(
                state=CircuitState.CLOSED,
                open_until=None,
                reason=None,
                consecutive_opens=0,
                last_close_attempt=None,
            ),
            success_posterior=BetaPosterior.prior(),
            latency_ewma_s=1.0,
            latency_p95_s=1.0,
            last_event_at=None,
            iq_observed=None,
            iq_variance=None,
            workload_iq={},
            consecutive_failures=0,
        )
        snap = RouteSnapshot(route=route, state=state)

        # Without hit
        ctx_no_hit = FeatureContext(
            workload=WorkloadClass.CHAT,
            estimated_input_tokens=100,
            estimated_output_tokens=50,
            provider_availability={"A": 1.0},
            prompt_cache_hits=frozenset(),
            session_recent_successes={},
            now=now_mono(),
            iq_normalizer=IQNormalizer([snap], WorkloadClass.CHAT),
        )
        assert prompt_cache_feature(snap, ctx_no_hit) == 0.0

        # With hit
        ctx_hit = FeatureContext(
            workload=WorkloadClass.CHAT,
            estimated_input_tokens=100,
            estimated_output_tokens=50,
            provider_availability={"A": 1.0},
            prompt_cache_hits=frozenset({"A/m1"}),
            session_recent_successes={},
            now=now_mono(),
            iq_normalizer=IQNormalizer([snap], WorkloadClass.CHAT),
        )
        assert prompt_cache_feature(snap, ctx_hit) == 1.0
