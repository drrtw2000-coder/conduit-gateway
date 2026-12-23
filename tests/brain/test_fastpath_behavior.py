from __future__ import annotations

from brain.fastpath import context_bucket_for
from brain.router import Brain
from ops.settings import RoutingSettings, WorkloadSettings
from tests.brain.test_calibration import _req, _route, _Snap


def test_fast_path_hit_rate_on_simulated_traffic():
    brain = Brain.from_settings(
        RoutingSettings(pool_size=4, exploration_rate=0.0),
        WorkloadSettings(),
        seed=0,
    )
    snap = _Snap(
        [
            _route("A", "m1", iq=80),
            _route("B", "m2", iq=75),
            _route("C", "m3", iq=70),
        ]
    )
    reqs = [_req() for _ in range(10)]

    hits = 0
    total = 0
    for _ in range(10):
        for req in reqs:
            decision = brain.select(req, snap, provider_availability={"A": 1.0, "B": 1.0, "C": 1.0})
            total += 1
            if decision.fast_path_hit:
                hits += 1

    assert hits / total >= 0.70


def test_context_bucket_boundaries():
    assert context_bucket_for(1_999) == "tiny"
    assert context_bucket_for(2_000) == "small"
    assert context_bucket_for(7_999) == "small"
    assert context_bucket_for(8_000) == "mid"
    assert context_bucket_for(31_999) == "mid"
    assert context_bucket_for(32_000) == "large"
    assert context_bucket_for(127_999) == "large"
    assert context_bucket_for(128_000) == "huge"


def test_exploration_bounded_and_never_top():
    brain = Brain.from_settings(
        RoutingSettings(pool_size=4, exploration_rate=0.05),
        WorkloadSettings(),
        seed=7,
    )
    snap = _Snap(
        [
            _route("A", "top", iq=90, alpha=100, beta=2),
            _route("B", "mid", iq=80, alpha=20, beta=5),
            _route("C", "low", iq=50, alpha=2, beta=2),
        ]
    )

    explored = 0
    for _ in range(10_000):
        decision = brain.select(_req(), snap, provider_availability={"A": 1.0, "B": 1.0, "C": 1.0})
        brain._fast_path.clear()
        if decision.explored:
            explored += 1
            assert (
                decision.selection.candidates[0].snapshot.route.key != _route("A", "top").route.key
            )

    assert explored < 600
