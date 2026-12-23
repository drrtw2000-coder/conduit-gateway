from brain.scoring.features import FeatureVector
from brain.scoring.scorer import ScoredCandidate
from brain.selector import select_diverse
from kernel.identity import ModelName, ProviderName, RouteKey
from kernel.types import (
    BetaPosterior,
    Capability,
    CircuitState,
    CircuitStatus,
    CostModel,
    Route,
    RouteSnapshot,
    RouteState,
)


def make_scored(provider: str, model: str, score: float) -> ScoredCandidate:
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


def test_select_empty_returns_empty():
    sel = select_diverse([], k=5, pin=None, state_version=1)
    assert sel.candidates == ()


def test_select_returns_at_most_k():
    scored = [make_scored("A", f"m{i}", 100 - i) for i in range(10)]
    sel = select_diverse(scored, k=3, pin=None, state_version=1)
    assert len(sel.candidates) == 3


def test_top_is_highest_score():
    scored = [
        make_scored("A", "m1", 5.0),
        make_scored("B", "m2", 9.0),
        make_scored("C", "m3", 1.0),
    ]
    sel = select_diverse(scored, k=3, pin=None, state_version=1)
    assert sel.candidates[0].snapshot.route.provider == "B"


def test_diversity_prefers_other_providers():
    scored = [
        make_scored("A", "m1", 10.0),
        make_scored("A", "m2", 9.0),
        make_scored("B", "m3", 8.0),
    ]
    sel = select_diverse(scored, k=2, pin=None, state_version=1)
    assert sel.candidates[0].snapshot.route.provider == "A"
    assert sel.candidates[1].snapshot.route.provider == "B"


def test_diversity_penalty_applies_to_negative_scores():
    scored = [
        make_scored("A", "m1", -1.0),
        make_scored("A", "m2", -2.0),
        make_scored("B", "m3", -3.0),
    ]
    sel = select_diverse(scored, k=2, pin=None, state_version=1)
    assert sel.candidates[0].snapshot.route.provider == "A"
    assert sel.candidates[1].snapshot.route.provider == "B"


def test_pin_promotes_to_top():
    scored = [
        make_scored("A", "m1", 10.0),
        make_scored("B", "m2", 5.0),
    ]
    sel = select_diverse(scored, k=2, pin=scored[1].snapshot.route.key, state_version=1)
    assert sel.candidates[0].snapshot.route.provider == "B"


def test_pin_ignored_if_not_in_pool():
    scored = [make_scored("A", "m1", 10.0)]
    nonexistent = RouteKey("Z/missing")
    sel = select_diverse(scored, k=1, pin=nonexistent, state_version=1)
    assert sel.candidates[0].snapshot.route.provider == "A"
