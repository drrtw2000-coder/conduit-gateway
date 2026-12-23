"""
Feature extraction.

Each feature is a function from (RouteSnapshot, request, context) -> float.
Features are designed to live in a roughly bounded log-space range
[-3, +3] so that a single feature can swing the score by at most ~e^3.

Features have no state of their own; all state comes from the snapshot
or context object.

A FeatureVector is just a NamedTuple of named floats — efficient,
serializable, and pattern-matchable in the scorer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import NamedTuple

from kernel.clock import Monotonic
from kernel.identity import RouteKey
from kernel.types import (
    RouteSnapshot,
    WorkloadClass,
)

__all__ = [
    "FeatureContext",
    "FeatureVector",
    "extract_features",
    "feature_names",
]


@dataclass(frozen=True, slots=True)
class FeatureContext:
    """
    Per-request context the feature extractors need.

    Built once by the Brain at the top of select() and passed to every
    feature extractor. Cheap to construct, never mutated.
    """

    workload: WorkloadClass
    estimated_input_tokens: int
    estimated_output_tokens: int
    provider_availability: dict[str, float]
    prompt_cache_hits: frozenset[str]
    session_recent_successes: dict[str, int]
    now: Monotonic
    iq_normalizer: "IQNormalizer"
    exploration_overrides: dict[str, float] = field(default_factory=dict)
    costs: dict[RouteKey, float] | None = None
    freshness_grace_s: float = 60.0
    freshness_decay_s: float = 840.0


class FeatureVector(NamedTuple):
    quality: float
    speed: float
    reliability: float
    cost: float
    availability: float
    freshness: float
    prompt_cache: float
    session_affinity: float
    exploration: float
    priority: float


def feature_names() -> tuple[str, ...]:
    return FeatureVector._fields


# ---------------------------------------------------------------------------
# IQ normalization
# ---------------------------------------------------------------------------


class IQNormalizer:
    """
    Z-score IQ values within the snapshot's route pool.

    Computed once per snapshot. Routes with no observed IQ fall back to
    curated IQ. The z-score is then clipped to a useful range.
    """

    def __init__(self, snapshots: list[RouteSnapshot], workload: WorkloadClass) -> None:
        ious: list[float] = []
        for s in snapshots:
            iq = self._blended_iq(s, workload)
            ious.append(iq)
        if not ious:
            self._mean = 50.0
            self._std = 10.0
            normalized: list[RouteSnapshot] = []
        else:
            self._mean = sum(ious) / len(ious)
            var = sum((iq - self._mean) ** 2 for iq in ious) / max(1, len(ious))
            self._std = max(5.0, math.sqrt(var))
            normalized = snapshots
        self._snapshots = normalized

    def z_score(self, snapshot: RouteSnapshot, workload: WorkloadClass) -> float:
        iq = self._blended_iq(snapshot, workload)
        return max(-3.0, min(3.0, (iq - self._mean) / self._std))

    @staticmethod
    def _blended_iq(s: RouteSnapshot, workload: WorkloadClass) -> float:
        observed = s.state.workload_iq.get(workload)
        if observed is None:
            observed = s.state.iq_observed
        if observed is None:
            return float(s.route.iq_curated)
        return 0.5 * s.route.iq_curated + 0.5 * observed


# ---------------------------------------------------------------------------
# Individual features
# ---------------------------------------------------------------------------


def quality_feature(snapshot: RouteSnapshot, ctx: FeatureContext) -> float:
    """Z-scored IQ; clipped to [-3, +3]."""
    return ctx.iq_normalizer.z_score(snapshot, ctx.workload)


def speed_feature(snapshot: RouteSnapshot, ctx: FeatureContext) -> float:
    """
    Log-saturated negative latency. Returns 0 when no latency data.

    A 100ms route returns ~+1.2; a 1s route returns 0; a 5s route returns -1.6.
    """
    latency = snapshot.state.latency_ewma_s
    if latency <= 0:
        return 0.0
    raw = -math.log(latency + 0.1) + math.log(1.1)
    return max(-2.0, min(2.0, raw))


def reliability_feature(snapshot: RouteSnapshot, ctx: FeatureContext) -> float:
    """
    log(p_success) clipped, using time-decayed posterior.

    A Beta(2,4) prior gives mean=0.33; log(0.33) = -1.1. As successes
    accumulate, mean approaches 1; log(0.99) approx -0.01.

    Uses effective_posterior(now) so long-idle routes see a decayed
    (less certain) posterior. For active routes (dt <= 60s) this is
    byte-identical to success_posterior.mean.
    """
    p = snapshot.state.effective_posterior(ctx.now).mean
    return max(-3.0, math.log(max(0.001, p)))


def cost_feature(snapshot: RouteSnapshot, ctx: FeatureContext) -> float:
    """Relative log cost against the current candidate pool."""
    if ctx.costs is None:
        costs = {
            s.route.key: s.route.cost.estimate(
                ctx.estimated_input_tokens,
                ctx.estimated_output_tokens,
            )
            for s in ctx.iq_normalizer._snapshots
        }
        object.__setattr__(ctx, "costs", costs)
    else:
        costs = ctx.costs
    cost = costs.get(snapshot.route.key, 0.0)
    positive_costs = [c for c in costs.values() if c > 0.000001]
    if cost <= 0.000001:
        return 3.0
    if not positive_costs:
        return -3.0
    avg_cost = sum(positive_costs) / len(positive_costs)
    max_cost = max(positive_costs)
    has_free = any(c <= 0.000001 for c in costs.values())
    if has_free and cost >= max_cost:
        return -3.0
    ratio = max(cost / avg_cost, 0.001)
    if ratio >= 1.0:
        return -0.001
    return max(-3.0, -math.log(ratio))


def availability_feature(snapshot: RouteSnapshot, ctx: FeatureContext) -> float:
    """log(provider availability), gracefully zero when unknown."""
    avail = ctx.provider_availability.get(str(snapshot.route.provider), 1.0)
    if avail <= 0:
        return -3.0
    return max(-3.0, math.log(avail))


def freshness_feature(snapshot: RouteSnapshot, ctx: FeatureContext) -> float:
    """
    Penalize stale evidence so newly-recovered routes get tried.

    No evidence ever: returns 0 (neutral). Recent evidence: returns 0.
    Stale (>5 min): negative, up to -1.
    """
    last = snapshot.state.last_event_at
    if last is None:
        return 0.0
    age = float(ctx.now) - float(last)
    if age < ctx.freshness_grace_s:
        return 0.0
    return max(-1.0, -(age - ctx.freshness_grace_s) / ctx.freshness_decay_s)


def prompt_cache_feature(snapshot: RouteSnapshot, ctx: FeatureContext) -> float:
    """+1 if this route has a hot prompt cache for this tenant+prefix."""
    if str(snapshot.route.key) in ctx.prompt_cache_hits:
        return 1.0
    return 0.0


def session_affinity_feature(snapshot: RouteSnapshot, ctx: FeatureContext) -> float:
    """log(1 + recent successes on this route in this session). Clipped at 2."""
    count = ctx.session_recent_successes.get(str(snapshot.route.key), 0)
    return min(2.0, math.log(1 + count))


def exploration_feature(snapshot: RouteSnapshot, ctx: FeatureContext) -> float:
    """
    Thompson-sample bonus.

    Computed by the bandit subsystem (see bandit.py). This stub returns
    0; the Brain replaces with the live sample.
    """
    return 0.0


def priority_feature(snapshot: RouteSnapshot, ctx: FeatureContext) -> float:
    """log(priority_hint). Operator's thumb on the scale."""
    return math.log(max(0.05, snapshot.route.priority_hint))


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------


def extract_features(snapshot: RouteSnapshot, ctx: FeatureContext) -> FeatureVector:
    return FeatureVector(
        quality=quality_feature(snapshot, ctx),
        speed=speed_feature(snapshot, ctx),
        reliability=reliability_feature(snapshot, ctx),
        cost=cost_feature(snapshot, ctx),
        availability=availability_feature(snapshot, ctx),
        freshness=freshness_feature(snapshot, ctx),
        prompt_cache=prompt_cache_feature(snapshot, ctx),
        session_affinity=session_affinity_feature(snapshot, ctx),
        exploration=0.0,
        priority=priority_feature(snapshot, ctx),
    )
