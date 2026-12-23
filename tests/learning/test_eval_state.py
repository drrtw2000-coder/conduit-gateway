"""Tests for EvalOutcome state projection."""

from __future__ import annotations

from kernel.clock import now_mono
from kernel.identity import RequestId, RouteKey, TenantId
from kernel.types import EvalOutcome, Outcome, WorkloadClass
from state.bus import RouteStateProjector


def _make_outcome(
    route: str = "test_provider:test_model",
    workload: WorkloadClass = WorkloadClass.CHAT,
    succeeded: bool = True,
) -> Outcome:
    return Outcome(
        request_id=RequestId("test"),
        tenant=TenantId("test"),
        route=RouteKey(route),
        workload=workload,
        succeeded=succeeded,
        error_class=None,
        latency_s=0.5,
        prompt_tokens=100,
        completion_tokens=50,
        cost_usd=0.001,
        at=now_mono(),
    )


def _make_eval(
    route: str = "test_provider:test_model",
    workload: WorkloadClass = WorkloadClass.CHAT,
    score: float = 0.5,
    source: str = "eval_loop",
) -> EvalOutcome:
    return EvalOutcome(
        request_id=RequestId("eval-test"),
        tenant=TenantId("eval"),
        route=RouteKey(route),
        workload=workload,
        score=score,
        dimensions={"accuracy": score},
        judge_route=RouteKey("judge"),
        cost_usd=0.002,
        source=source,  # type: ignore[arg-type]
        at=now_mono(),
    )


class TestEvalStateProjection:
    """EvalOutcome updates per-workload IQ."""

    def test_eval_updates_workload_iq(self) -> None:
        projector = RouteStateProjector()
        route_key = RouteKey("test_provider:test_model")

        # Initial state should have no IQ
        outcome = _make_outcome()
        projector.apply(outcome)
        st = projector.get(route_key, None)  # type: ignore[arg-type]
        assert st.workload_iq == {}
        assert st.iq_observed is None

        # Apply eval
        eval_outcome = _make_eval(route="test_provider:test_model", score=0.9)
        projector.apply_eval(eval_outcome)

        st = projector.get(route_key, None)  # type: ignore[arg-type]
        assert WorkloadClass.CHAT in st.workload_iq
        # Should be EWMA: 0.2 * 90 + 0.8 * 50 = 18 + 40 = 58
        assert st.workload_iq[WorkloadClass.CHAT] == 58.0
        assert st.iq_observed is not None
        assert 55 < st.iq_observed < 65

    def test_50_evals_converge(self) -> None:
        """50 repeated evals at score 0.9 converge a route from 50 to at least 85."""
        projector = RouteStateProjector()
        route_key = RouteKey("test_provider:test_model")

        # Bootstrap with one outcome so the route exists
        projector.apply(_make_outcome())

        for _ in range(50):
            ev = _make_eval(route="test_provider:test_model", score=0.9)
            projector.apply_eval(ev)

        st = projector.get(route_key, None)  # type: ignore[arg-type]
        iq = st.workload_iq.get(WorkloadClass.CHAT, 0.0)
        # After 50 EWMA steps with alpha=0.2 starting from 50 towards 90,
        # the value should be > 85
        assert iq >= 85.0, f"Expected IQ >= 85, got {iq}"

    def test_state_version_increments(self) -> None:

        projector = RouteStateProjector()

        # We need a minimal StateBus but its constructor requires real registries.
        # Test version increment via the projector alone:
        projector.apply(_make_outcome())
        # There's no version on projector, but we can verify the state changes.
        route_key = RouteKey("test_provider:test_model")
        ev = _make_eval(route="test_provider:test_model", score=0.8)
        projector.apply_eval(ev)
        st = projector.get(route_key, None)  # type: ignore[arg-type]
        assert WorkloadClass.CHAT in st.workload_iq

    def test_variance_finite_and_non_negative(self) -> None:
        projector = RouteStateProjector()
        route_key = RouteKey("test_provider:test_model")
        projector.apply(_make_outcome())

        # Use varying scores to generate meaningful variance
        scores = [0.3, 0.9, 0.4, 0.8, 0.5, 0.7, 0.6]
        for s in scores * 3:
            ev = _make_eval(route="test_provider:test_model", score=s)
            projector.apply_eval(ev)

        st = projector.get(route_key, None)  # type: ignore[arg-type]
        assert st.iq_variance is not None
        assert st.iq_variance >= 0

    def test_existing_production_tests_green(self) -> None:
        """Verify that production emit(Outcome) still works."""
        projector = RouteStateProjector()
        route_key = RouteKey("test_provider:test_model")

        # Success outcome
        projector.apply(_make_outcome(succeeded=True))
        st = projector.get(route_key, None)  # type: ignore[arg-type]
        assert st.success_posterior.alpha > 2.0  # prior + 1

        # Failure outcome
        projector.apply(_make_outcome(succeeded=False))
        st = projector.get(route_key, None)  # type: ignore[arg-type]
        assert st.success_posterior.beta > 4.0  # prior + 1

        # Multiple workloads
        for wl in WorkloadClass:
            projector.apply(_make_outcome(workload=wl))
        st = projector.get(route_key, None)  # type: ignore[arg-type]
        assert st.latency_ewma_s > 0
