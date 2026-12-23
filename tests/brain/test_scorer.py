from dataclasses import replace

from brain.scoring.scorer import Scorer
from kernel.types import WorkloadClass
from ops.settings import WorkloadWeights
from tests.brain.test_features import make_ctx, make_snapshot


def test_scorer_is_deterministic():
    snaps = [make_snapshot(iq=70), make_snapshot(iq=50)]
    ctx = make_ctx(snaps)
    scorer = Scorer({WorkloadClass.CHAT: WorkloadWeights()})
    a = scorer.score(snaps[0], ctx).score
    b = scorer.score(snaps[0], ctx).score
    assert a == b


def test_scorer_applies_exploration_overrides():
    snap = make_snapshot(iq=50)
    ctx = make_ctx([snap])
    ctx = replace(ctx, exploration_overrides={str(snap.route.key): 2.0})
    scorer = Scorer({WorkloadClass.CHAT: WorkloadWeights(exploration=1.0)})
    assert scorer.score(snap, ctx).features.exploration == 2.0


def test_scorer_ranks_higher_quality_above():
    high = make_snapshot(iq=80, alpha=20, beta=2)
    low = make_snapshot(iq=40, alpha=20, beta=2)
    ctx = make_ctx([high, low])
    weights = WorkloadWeights(quality=2.0, speed=0.5, reliability=1.0)
    scorer = Scorer({WorkloadClass.CHAT: weights})
    assert scorer.score(high, ctx).score > scorer.score(low, ctx).score


def test_reliability_can_outweigh_speed_when_weighted():
    fast_flaky = make_snapshot(iq=50, latency=0.1, alpha=2, beta=8)
    slow_solid = make_snapshot(iq=50, latency=2.0, alpha=20, beta=1)
    ctx = make_ctx([fast_flaky, slow_solid])
    high_rel_weights = WorkloadWeights(reliability=2.0, speed=0.3)
    high_speed_weights = WorkloadWeights(reliability=0.3, speed=2.0)
    rel_scorer = Scorer({WorkloadClass.CHAT: high_rel_weights})
    speed_scorer = Scorer({WorkloadClass.CHAT: high_speed_weights})
    assert rel_scorer.score(slow_solid, ctx).score > rel_scorer.score(fast_flaky, ctx).score
    assert speed_scorer.score(fast_flaky, ctx).score > speed_scorer.score(slow_solid, ctx).score


def test_workload_weights_change_ranking():
    chat_w = WorkloadWeights(quality=0.5, speed=2.0)
    essay_w = WorkloadWeights(quality=2.0, speed=0.5)
    high_q = make_snapshot(iq=80, latency=3.0)
    fast = make_snapshot(iq=40, latency=0.2)
    ctx_chat = make_ctx([high_q, fast])
    ctx_essay = make_ctx([high_q, fast])
    ctx_essay = replace(ctx_chat, workload=WorkloadClass.ESSAY)
    scorer = Scorer({WorkloadClass.CHAT: chat_w, WorkloadClass.ESSAY: essay_w})
    chat_order = sorted([high_q, fast], key=lambda s: -scorer.score(s, ctx_chat).score)
    essay_order = sorted([high_q, fast], key=lambda s: -scorer.score(s, ctx_essay).score)
    assert chat_order[0] is fast
    assert essay_order[0] is high_q
