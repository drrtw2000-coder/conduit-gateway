"""Test bandit sampler with effective_posterior time-decay."""

import random
from types import SimpleNamespace

from brain.bandit import BanditSampler
from kernel.identity import RouteKey
from kernel.types import (
    POSTERIOR_HALF_LIFE_S,
    BetaPosterior,
    CircuitState,
    CircuitStatus,
    RouteState,
    WorkloadClass,
)


def _snap(key, alpha, beta, last):
    route = SimpleNamespace(key=RouteKey(key), provider=key.split("/")[0], model=key.split("/")[1])
    state = RouteState(
        circuit=CircuitStatus(CircuitState.CLOSED, None, None, 0, None),
        success_posterior=BetaPosterior(alpha=alpha, beta=beta),
        latency_ewma_s=0.0,
        latency_p95_s=0.0,
        last_event_at=last,
        iq_observed=None,
        iq_variance=None,
        workload_iq={},
        consecutive_failures=0,
    )
    return SimpleNamespace(route=route, state=state)


def test_no_exploration_when_rate_zero():
    b = BanditSampler(exploration_rate=0.0, rng=random.Random(0))
    snaps = [_snap("Groq/a", 5, 5, 1000.0)]
    assert b.sample(snaps, RouteKey("Groq/a"), WorkloadClass.CHAT, now=1000.0) == {}


def test_sample_accepts_now_and_returns_override_shape():
    b = BanditSampler(exploration_rate=1.0, rng=random.Random(42))
    snaps = [
        _snap("Groq/a", 50, 2, 1000.0),  # hot, confident-good
        _snap("Cerebras/b", 2, 40, 500.0),
    ]  # idle-bad
    out = b.sample(
        snaps, RouteKey("Groq/a"), WorkloadClass.CHAT, now=500.0 + 3 * POSTERIOR_HALF_LIFE_S
    )
    assert out == {} or (len(out) == 1 and next(iter(out.values())) == 1000.0)


def test_far_future_now_does_not_crash():
    b = BanditSampler(exploration_rate=1.0, rng=random.Random(7))
    snaps = [_snap("Groq/a", 3, 3, 0.0)]
    b.sample(snaps, RouteKey("Groq/a"), WorkloadClass.CHAT, now=1e12)  # no exception
