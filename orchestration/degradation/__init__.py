"""
Degradation strategies for routes that lack native capabilities.
"""

from orchestration.degradation.pipeline import DegradationPipeline, DegradationPlan, PlanKind

__all__ = ["DegradationPipeline", "DegradationPlan", "PlanKind"]
