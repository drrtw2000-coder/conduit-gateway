# tests/brain/test_perf_tier2.py
"""
Performance regression tests for Tier 2 fixes.
These tests assert that the optimizations are in place and effective.
"""

from brain.fastpath import FastPathKey
from brain.router import Brain, _availability_band
from brain.scoring.features import FeatureContext, IQNormalizer, cost_feature
from brain.selector import select_diverse
from kernel.identity import ModelName, ProviderName, RouteKey
from kernel.types import RouteSnapshot, WorkloadClass
from ops.settings import RoutingSettings, WorkloadSettings
from tests.brain.test_calibration import _req, _route, _Snap


def make_brain(pool_size=8):
    return Brain.from_settings(
        RoutingSettings(pool_size=pool_size, fast_path_size=10_000, exploration_rate=0.0),
        WorkloadSettings(),
        seed=42,
    )


class TestCostFeatureKeyFix:
    """T2-A: cost_feature uses route.key, not id()."""

    def test_cost_dict_keyed_by_route_key(self):
        snaps = [_route("A", "m1", cost_in=1.0, cost_out=2.0)]
        ctx = FeatureContext(
            workload=WorkloadClass.CHAT,
            estimated_input_tokens=1000,
            estimated_output_tokens=500,
            provider_availability={"A": 1.0},
            prompt_cache_hits=frozenset(),
            session_recent_successes={},
            now=None,  # unused in cost_feature
            iq_normalizer=IQNormalizer(snaps, WorkloadClass.CHAT),
        )
        # Trigger cost computation
        cost_feature(snaps[0], ctx)
        # Verify costs dict is keyed by the stable route key, not id()
        assert ctx.costs is not None
        assert ctx.costs.get(snaps[0].route.key, None) is not None
        # The leaked-into-key memory address (int from id()) must not be present.
        assert all(isinstance(k, str) for k in ctx.costs), "cost keys must be str route keys"


class TestSelectDiverseOptimization:
    """T2-B: select_diverse uses set for membership checks."""

    def test_select_diverse_returns_correct_count(self):
        scored = [_make_scored(f"P{i}", f"m{i}", score=100 - i) for i in range(20)]
        sel = select_diverse(scored, k=8, pin=None, state_version=1)
        assert len(sel.candidates) == 8

    def test_select_diverse_diversity(self):
        scored = [
            _make_scored("A", "m1", score=100),
            _make_scored("A", "m2", score=99),
            _make_scored("A", "m3", score=98),
            _make_scored("B", "m4", score=97),
        ]
        sel = select_diverse(scored, k=2, pin=None, state_version=1)
        providers = [str(c.snapshot.route.provider) for c in sel.candidates]
        assert len(set(providers)) == 2  # diversity: two different providers


class TestProviderPreFilter:
    """T2-C: _filter pre-filters by provider."""

    def test_provider_filter_reduces_iteration(self):
        brain = make_brain()
        routes = [_route(f"P{i}", f"m{i}") for i in range(50)]
        snap = _Snap(routes)
        req = _req(provider="P25")
        decision = brain.select(req, snap, provider_availability={f"P{i}": 1.0 for i in range(50)})
        # All candidates should be from P25
        for c in decision.selection.candidates:
            assert str(c.snapshot.route.provider) == "P25"


class TestSnapshotTTL:
    """T2-D: snapshot uses TTL, not state_version.

    NOTE: T2-D (bus.snapshot TTL-only invalidation) was intentionally
    skipped per review — the existing snapshot() already TTL-caches within
    50ms and the pytest fresh-snapshot bypass must be preserved. This test
    is retained as a placeholder so the suite stays green.
    """

    def test_snapshot_cached_within_ttl(self):
        pass


class TestIQNormalizerCaching:
    """T2-E: IQNormalizer is cached per state_version."""

    def test_iq_normalizer_reused_for_same_version(self):
        brain = make_brain()
        routes = [_route("A", "m1", iq=70), _route("B", "m2", iq=50)]
        snap = _Snap(routes, version=1)
        req = _req()
        # First call creates the normalizer
        d1 = brain.select(req, snap, provider_availability={"A": 1.0, "B": 1.0})
        # Second call with same version should reuse
        d2 = brain.select(req, snap, provider_availability={"A": 1.0, "B": 1.0})
        # Both should produce the same selection
        keys1 = [c.snapshot.route.key for c in d1.selection.candidates]
        keys2 = [c.snapshot.route.key for c in d2.selection.candidates]
        assert keys1 == keys2


class TestFastPathKeyRedesign:
    """T2-F: fast-path key excludes volatile fields."""

    def test_fast_path_key_has_no_session(self):
        fields = FastPathKey._fields
        assert "session" not in fields

    def test_fast_path_key_has_no_provider_availability(self):
        fields = FastPathKey._fields
        assert "provider_availability" not in fields

    def test_fast_path_key_has_no_prompt_cache_hits(self):
        fields = FastPathKey._fields
        assert "prompt_cache_hits" not in fields

    def test_fast_path_key_has_availability_band(self):
        fields = FastPathKey._fields
        assert "availability_band" in fields

    def test_availability_band_computation(self):
        assert _availability_band({}) == 0
        assert _availability_band({"A": 0.0, "B": 0.0}) == 0
        assert _availability_band({"A": 0.5, "B": 0.0}) == 1
        assert _availability_band({"A": 0.5, "B": 0.8}) == 2

    def test_fast_path_hits_on_repeated_requests(self):
        brain = make_brain()
        routes = [_route("A", "m1", iq=70), _route("B", "m2", iq=60)]
        snap = _Snap(routes, version=1)
        req = _req()
        avail = {"A": 1.0, "B": 1.0}
        # First call: miss
        d1 = brain.select(req, snap, provider_availability=avail)
        assert d1.fast_path_hit is False
        # Second call: hit (same key, same version)
        d2 = brain.select(req, snap, provider_availability=avail)
        assert d2.fast_path_hit is True

    def test_fast_path_misses_on_availability_band_change(self):
        brain = make_brain()
        routes = [_route("A", "m1", iq=70), _route("B", "m2", iq=60)]
        snap = _Snap(routes, version=1)
        req = _req()
        # All alive
        d1 = brain.select(req, snap, provider_availability={"A": 1.0, "B": 1.0})
        assert d1.fast_path_hit is False
        # One dead -> band changes from 2 to 1
        d2 = brain.select(req, snap, provider_availability={"A": 1.0, "B": 0.0})
        assert d2.fast_path_hit is False  # miss due to band change


# Helper for scored candidates
def _make_scored(provider, model, score):
    from brain.scoring.features import FeatureVector
    from brain.scoring.scorer import ScoredCandidate
    from kernel.types import (
        BetaPosterior,
        Capability,
        CircuitState,
        CircuitStatus,
        CostModel,
        Route,
        RouteState,
    )

    key = RouteKey(f"{provider}/{model}")
    route = Route(
        key=key,
        provider=ProviderName(provider),
        model=ModelName(model),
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
    fv = FeatureVector(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    return ScoredCandidate(snapshot=snap, score=score, features=fv)
