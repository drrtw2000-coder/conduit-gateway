"""Unit tests for telemetry/feedback.py — FeedbackObserver.

Covers the real-time learning-telemetry broadcaster: fast/slow loop event
publishing, history ring-buffer replay for late joiners, multi-subscriber
fan-out, and dead-subscriber cleanup."""

from __future__ import annotations

from types import SimpleNamespace

from telemetry.feedback import FeedbackEvent, FeedbackObserver


def _outcome(succeeded: bool, route="Groq/a") -> SimpleNamespace:
    return SimpleNamespace(
        route=route,
        succeeded=succeeded,
        error_class="none" if succeeded else "UPSTREAM_5XX",
        latency_s=0.1,
        cost_usd=0.001,
        prompt_tokens=10,
        completion_tokens=5,
    )


def _eval_outcome(route="Groq/a") -> SimpleNamespace:
    return SimpleNamespace(
        route=route,
        source="judge",
        score=0.9,
        dimensions={"quality": 0.9},
        cost_usd=0.002,
        judge_route="Groq/b",
    )


async def test_register_outcome_publishes_and_rewards_or_penalizes():
    obs = FeedbackObserver(history_capacity=10)
    obs.register_outcome(_outcome(True), (5, 5), (6, 4))
    obs.register_outcome(_outcome(False), (5, 5), (4, 6))

    history = obs._history.snapshot()
    assert len(history) == 2
    assert history[0].event_type == "reward"
    assert history[1].event_type == "penalty"
    assert history[0].loop_type == "fast"


async def test_register_eval_publishes_slow_event():
    obs = FeedbackObserver(history_capacity=10)
    obs.register_eval(_eval_outcome())

    history = obs._history.snapshot()
    assert len(history) == 1
    assert history[0].event_type == "judge_eval"
    assert history[0].loop_type == "slow"
    assert history[0].payload["score"] == 0.9


async def test_subscriber_receives_live_events():
    obs = FeedbackObserver(history_capacity=10)
    stream = obs.subscribe()
    obs.register_outcome(_outcome(True), (5, 5), (6, 4))

    event = await stream.__anext__()
    assert isinstance(event, FeedbackEvent)
    assert event.event_type == "reward"


async def test_subscriber_replays_history_on_join():
    obs = FeedbackObserver(history_capacity=10)
    obs.register_outcome(_outcome(True), (5, 5), (6, 4))
    obs.register_outcome(_outcome(False), (5, 5), (4, 6))

    stream = obs.subscribe()
    first = await stream.__anext__()
    second = await stream.__anext__()
    assert first.event_type == "reward"
    assert second.event_type == "penalty"


async def test_multiple_subscribers_each_receive_event():
    obs = FeedbackObserver(history_capacity=10)
    s1 = obs.subscribe()
    s2 = obs.subscribe()

    obs.register_outcome(_outcome(True), (5, 5), (6, 4))

    e1 = await s1.__anext__()
    e2 = await s2.__anext__()
    assert e1.event_type == e2.event_type == "reward"


async def test_dead_subscriber_is_removed_without_crash():
    obs = FeedbackObserver(history_capacity=10)

    class _BrokenQueue:
        def put_nowait(self, event):
            raise RuntimeError("subscriber dead")

    broken = _BrokenQueue()
    obs._subscribers.append(broken)

    # Should not raise despite a broken subscriber.
    obs.register_outcome(_outcome(True), (5, 5), (6, 4))

    assert broken not in obs._subscribers
    assert len(obs._history.snapshot()) == 1
