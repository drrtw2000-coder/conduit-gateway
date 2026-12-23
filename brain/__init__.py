"""
Phase 3 — The Brain: routing decision engine.

The Brain is a pure function from (CanonicalRequest, Snapshot) → Selection.
It composes workload classification, feature extraction, scoring,
Thompson-sampling exploration, diverse top-K selection, session pinning,
and a fast-path cache.
"""

from brain.router import Brain, NoViableRoute, RoutingDecision

__all__ = ["Brain", "NoViableRoute", "RoutingDecision"]
