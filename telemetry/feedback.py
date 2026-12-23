"""
FeedbackObserver: real-time telemetry for Bayesian routing mutations.

Hooks into the RouteStateProjector to capture every posterior update
(fast loop from Outcomes) and quality evaluation (slow loop from
EvalOutcomes), then broadcasts them to SSE subscribers.

Late-joining clients receive a replay of the most recent events from
a RingBuffer so they never see a blank screen.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator

from kernel.concurrency import BoundedAsyncQueue, OverflowPolicy, RingBuffer
from kernel.identity import RouteKey
from kernel.types import EvalOutcome, Outcome

__all__ = ["FeedbackEvent", "FeedbackObserver"]

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FeedbackEvent:
    """A high-fidelity telemetry event representing a state mutation."""

    ts: float
    loop_type: str  # "fast" (Outcome) or "slow" (EvalOutcome/Shadow)
    route: RouteKey
    event_type: str  # "penalty", "reward", "judge_eval", "capability_restore"
    payload: dict[str, Any]


class FeedbackObserver:
    """
    Hooks into the RouteStateProjector to capture systemic learning
    mutations and broadcasts them to dashboard subscribers.

    Uses a RingBuffer for history so late-joining SSE clients receive
    a replay of recent events immediately upon connection.
    """

    def __init__(self, history_capacity: int = 200) -> None:
        self._history: RingBuffer[FeedbackEvent] = RingBuffer(capacity=history_capacity)
        self._subscribers: list[BoundedAsyncQueue[FeedbackEvent]] = []

    def register_outcome(
        self,
        outcome: Outcome,
        posterior_before: tuple[float, float],
        posterior_after: tuple[float, float],
    ) -> None:
        """Record a fast-loop Bayesian update from a request Outcome."""
        event_type = "reward" if outcome.succeeded else "penalty"
        self._publish(
            FeedbackEvent(
                ts=time.time(),
                loop_type="fast",
                route=outcome.route,
                event_type=event_type,
                payload={
                    "error_class": outcome.error_class,
                    "latency_s": outcome.latency_s,
                    "cost_usd": outcome.cost_usd,
                    "tokens": outcome.prompt_tokens + outcome.completion_tokens,
                    "posterior_before": posterior_before,
                    "posterior_after": posterior_after,
                    "success_prob": posterior_after[0] / (posterior_after[0] + posterior_after[1]),
                },
            )
        )

    def register_eval(self, outcome: EvalOutcome) -> None:
        """Record a slow-loop evaluation from the judge/shadow system."""
        self._publish(
            FeedbackEvent(
                ts=time.time(),
                loop_type="slow",
                route=outcome.route,
                event_type="judge_eval",
                payload={
                    "source": outcome.source,
                    "score": outcome.score,
                    "dimensions": outcome.dimensions,
                    "cost_usd": outcome.cost_usd,
                    "judge_route": str(outcome.judge_route),
                },
            )
        )

    def _publish(self, event: FeedbackEvent) -> None:
        self._history.push(event)
        dead_subs: list[BoundedAsyncQueue[FeedbackEvent]] = []
        for sub in self._subscribers:
            try:
                sub.put_nowait(event)
            except Exception:
                log.debug("feedback: subscriber put failed", exc_info=True)
                dead_subs.append(sub)
        for sub in dead_subs:
            self._subscribers.remove(sub)

    def subscribe(self) -> AsyncIterator[FeedbackEvent]:
        """Create a new subscription.

        Replays the ring buffer history into the subscriber queue so
        late-joining UI clients aren't staring at a blank screen,
        then yields live events as they arrive.
        """
        sub: BoundedAsyncQueue[FeedbackEvent] = BoundedAsyncQueue(
            capacity=256, policy=OverflowPolicy.DROP_OLDEST
        )
        self._subscribers.append(sub)

        # Replay recent history for late-joining clients
        for event in self._history.snapshot():
            sub.put_nowait(event)

        return self._consume(sub)

    async def _consume(self, q: BoundedAsyncQueue[FeedbackEvent]) -> AsyncIterator[FeedbackEvent]:
        try:
            while True:
                yield await q.get()
        finally:
            if q in self._subscribers:
                self._subscribers.remove(q)
