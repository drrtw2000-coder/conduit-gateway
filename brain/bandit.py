"""
Thompson sampling for exploration.

The Brain runs the deterministic scorer first. With probability
epsilon_workload, it also runs the bandit, which:

1. Samples from each route's posterior reliability (Beta).
2. Picks the route with the highest sampled value.
3. Injects an exploration bonus into that route's feature vector that
   pushes it into the top-K.

This is principled exploration: in expectation, exploration concentrates
on routes whose posterior overlaps the current best — the routes where
new evidence is most informative.

Per (workload, route) exploration decay: as evidence accumulates, the
posterior tightens; Thompson samples concentrate around the mean; and
the bonus shrinks naturally.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from kernel.clock import Monotonic
from kernel.identity import RouteKey
from kernel.types import RouteSnapshot, WorkloadClass

__all__ = ["BanditSampler", "ExplorationOverrides"]


# Standard library random.betavariate samples Beta(alpha, beta).
# For Phase 3 the sampler is per-call; future work can vectorize.

ExplorationOverrides = dict[str, float]


@dataclass(frozen=True, slots=True)
class BanditSampler:
    """
    Per-workload exploration rate. Returns a dict of route_key -> bonus.

    A route gets a bonus of +1000.0 (large enough to move it into top-K
    regardless of its deterministic score) iff:
    - The exploration coin flip fires (with prob exploration_rate)
    - The Thompson sample from this route's posterior is the max
    - The route is not already the top deterministic candidate
    """

    exploration_rate: float
    rng: random.Random

    def sample(
        self,
        snapshots: list[RouteSnapshot],
        deterministic_top: RouteKey | None,
        workload: WorkloadClass,
        now: Monotonic,  # NEW
    ) -> ExplorationOverrides:
        if self.exploration_rate <= 0 or not snapshots:
            return {}
        if self.rng.random() >= self.exploration_rate:
            return {}

        best_key: RouteKey | None = None
        best_index = 0
        best_sample = -1.0
        for i, s in enumerate(snapshots):
            post = s.state.effective_posterior(now)  # was success_posterior
            sample = self.rng.betavariate(post.alpha, post.beta)
            if sample > best_sample:
                best_sample = sample
                best_key = s.route.key
                best_index = i

        if best_key is None:
            return {}
        if best_key == deterministic_top:
            non_top_indices = [
                i for i, s in enumerate(snapshots) if s.route.key != deterministic_top
            ]
            if not non_top_indices:
                non_top_indices = [
                    i
                    for i in range(len(snapshots))
                    if i != best_index and snapshots[i].route.key == deterministic_top
                ]
            if not non_top_indices:
                return {}
            non_top = [snapshots[i] for i in non_top_indices]

            def _ev(s: RouteSnapshot) -> float:
                p = s.state.effective_posterior(now)  # decayed => idle counts as more uncertain
                return 1.0 / max(1.0, p.alpha + p.beta)

            total_uncertainty = sum(_ev(s) for s in snapshots)
            non_top_uncertainty = sum(_ev(s) for s in non_top)
            probability = min(0.5, max(0.05, non_top_uncertainty / max(total_uncertainty, 0.001)))
            if self.rng.random() >= probability:
                return {}
            best_key = self.rng.choice(non_top).route.key
        return {str(best_key): 1000.0}
