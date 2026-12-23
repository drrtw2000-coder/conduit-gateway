"""
Top-K selection with provider diversity.

Given scored candidates, return an ordered list of length <= K where:
- The top entry is the highest-scoring viable candidate.
- Subsequent entries prefer provider diversity (penalize same-provider).
- Pinned sessions can promote a specific route to position 0 if it's
  in the viable pool.

The selector takes already-filtered candidates (capability, context,
circuit, budget, tenant policy filters have been applied upstream).
"""

from __future__ import annotations

from dataclasses import dataclass

from brain.scoring.scorer import ScoredCandidate
from kernel.identity import RouteKey

__all__ = ["Selection", "select_diverse"]


@dataclass(frozen=True, slots=True)
class Selection:
    """The ordered list the executor will attempt."""

    candidates: tuple[ScoredCandidate, ...]
    state_version: int


def select_diverse(
    scored: list[ScoredCandidate],
    *,
    k: int,
    pin: RouteKey | None = None,
    state_version: int,
) -> Selection:
    """
    Pick top-K with provider diversity.

    Algorithm:
    1. Group by provider; sort each group descending by score.
    2. Heap-pop next-best entry from each provider, applying a per-provider
       penalty divisor (later picks from the same provider are demoted).
    3. If pin is set and present in the scored list, promote it to position 0.
    """
    if not scored:
        return Selection(candidates=(), state_version=state_version)

    k = max(0, min(k, len(scored)))

    remaining = sorted(scored, key=lambda c: -c.score)
    chosen: list[ScoredCandidate] = []
    chosen_keys: set[RouteKey] = set()  # O(1) membership check
    chosen_providers: set[str] = set()

    def add_candidate(candidate: ScoredCandidate) -> None:
        chosen.append(candidate)
        chosen_keys.add(candidate.snapshot.route.key)
        chosen_providers.add(str(candidate.snapshot.route.provider))

    if pin is not None:
        pinned = next(
            (candidate for candidate in remaining if candidate.snapshot.route.key == pin),
            None,
        )
        if pinned is not None:
            add_candidate(pinned)

    # Diversity pass: one candidate per provider, in score order
    for candidate in remaining:
        if len(chosen) == k:
            break
        if candidate.snapshot.route.key in chosen_keys:
            continue
        provider = str(candidate.snapshot.route.provider)
        if provider not in chosen_providers:
            add_candidate(candidate)

    # Fill pass: remaining slots regardless of provider
    for candidate in remaining:
        if len(chosen) == k:
            break
        if candidate.snapshot.route.key in chosen_keys:
            continue
        add_candidate(candidate)

    return Selection(candidates=tuple(chosen), state_version=state_version)
