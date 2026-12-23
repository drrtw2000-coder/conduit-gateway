from __future__ import annotations

import time

import pytest

from brain.router import Brain
from ops.settings import RoutingSettings, WorkloadSettings
from tests.brain.test_calibration import _req, _route, _Snap


@pytest.mark.benchmark
def test_fast_path_under_50us_average():
    brain = Brain.from_settings(
        RoutingSettings(pool_size=4, exploration_rate=0.0),
        WorkloadSettings(),
        seed=0,
    )
    snap = _Snap([_route("A", "m1"), _route("B", "m2")])
    req = _req()

    brain.select(req, snap, provider_availability={"A": 1.0, "B": 1.0})

    iterations = 10_000
    t0 = time.perf_counter_ns()
    for _ in range(iterations):
        brain.select(req, snap, provider_availability={"A": 1.0, "B": 1.0})
    elapsed_ns = time.perf_counter_ns() - t0

    assert elapsed_ns / iterations / 1_000 < 50


@pytest.mark.benchmark
def test_slow_path_500_routes_under_8ms_average():
    brain = Brain.from_settings(
        RoutingSettings(pool_size=8, exploration_rate=0.0),
        WorkloadSettings(),
        seed=0,
    )
    routes = [_route(f"P{i % 20}", f"m{i}", iq=40 + i % 40) for i in range(500)]
    snap = _Snap(routes)
    req = _req()
    availability = {f"P{i}": 1.0 for i in range(20)}

    # Warm up (cache/JIT/cold imports) so the timed trials measure steady state.
    for _ in range(20):
        brain._fast_path.clear()
        brain.select(req, snap, provider_availability=availability)

    # Run several timed trials and take the median to tolerate one-off load
    # spikes (GC, scheduler contention) without weakening the budget guard.
    iterations = 100
    per_trial_ms: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter_ns()
        for _ in range(iterations):
            brain._fast_path.clear()
            brain.select(req, snap, provider_availability=availability)
        elapsed_ms = (time.perf_counter_ns() - t0) / iterations / 1_000_000
        per_trial_ms.append(elapsed_ms)

    per_trial_ms.sort()
    median_ms = per_trial_ms[len(per_trial_ms) // 2]

    assert median_ms < 8.0, f"median select time {median_ms:.2f}ms >= 8ms budget"
