import random

from brain.bandit import BanditSampler
from kernel.types import WorkloadClass
from tests.brain.test_features import make_snapshot


def test_no_exploration_returns_empty():
    snaps = [make_snapshot() for _ in range(3)]
    b = BanditSampler(exploration_rate=0.0, rng=random.Random(0))
    assert (
        b.sample(snaps, deterministic_top=snaps[0].route.key, workload=WorkloadClass.CHAT, now=0.0)
        == {}
    )


def test_exploration_can_fire():
    snaps = [
        make_snapshot(alpha=20, beta=2, provider="Top"),
        make_snapshot(alpha=2, beta=20, provider="Underdog"),
    ]
    fired = 0
    for seed in range(200):
        b = BanditSampler(exploration_rate=1.0, rng=random.Random(seed))
        result = b.sample(
            snaps, deterministic_top=snaps[0].route.key, workload=WorkloadClass.CHAT, now=0.0
        )
        if result:
            fired += 1
    assert 0 < fired < 200


def test_explored_route_never_equals_deterministic_top():
    snaps = [make_snapshot(alpha=10 + i, beta=10, provider=f"R{i}") for i in range(5)]
    b = BanditSampler(exploration_rate=1.0, rng=random.Random(0))
    for _ in range(100):
        result = b.sample(
            snaps, deterministic_top=snaps[0].route.key, workload=WorkloadClass.CHAT, now=0.0
        )
        for k in result:
            assert k != str(snaps[0].route.key)
