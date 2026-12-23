"""
The scorer.

score = sum w_f * feature_f(snapshot, ctx)

Weights are workload-conditional from settings. The result is a log-space
score; selection compares scores directly (higher is better) or via
softmax sampling.

The scorer is pure. Same snapshot + same context = same score.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

from brain.scoring.features import FeatureContext, FeatureVector, extract_features
from kernel.types import RouteSnapshot, WorkloadClass
from ops.settings import WorkloadWeights

__all__ = ["ScoredCandidate", "Scorer"]


class ScoredCandidate(NamedTuple):
    snapshot: RouteSnapshot
    score: float
    features: FeatureVector


@dataclass(frozen=True, slots=True)
class Scorer:
    """
    Per-workload weighted feature combination.

    Weights are looked up from settings at construction. To change weights
    at runtime, replace the Scorer instance (cheap — it holds no state).
    """

    weights_by_workload: dict[WorkloadClass, WorkloadWeights]

    def score(self, snapshot: RouteSnapshot, ctx: FeatureContext) -> ScoredCandidate:
        features = extract_features(snapshot, ctx)
        exploration = ctx.exploration_overrides.get(str(snapshot.route.key), 0.0)
        features = features._replace(exploration=exploration)
        weights = self.weights_by_workload.get(ctx.workload) or _default_weights()
        score = self._combine(features, weights)
        return ScoredCandidate(snapshot=snapshot, score=score, features=features)

    def score_all(
        self,
        snapshots: list[RouteSnapshot],
        ctx: FeatureContext,
    ) -> list[ScoredCandidate]:
        return [self.score(s, ctx) for s in snapshots]

    @staticmethod
    def _combine(f: FeatureVector, w: WorkloadWeights) -> float:
        return (
            w.quality * f.quality
            + w.speed * f.speed
            + w.reliability * f.reliability
            + w.cost * f.cost
            + w.availability * f.availability
            + w.freshness * f.freshness
            + w.prompt_cache * f.prompt_cache
            + w.session_affinity * f.session_affinity
            + w.exploration * f.exploration
            + w.priority * f.priority
        )


def _default_weights() -> WorkloadWeights:
    return WorkloadWeights()
