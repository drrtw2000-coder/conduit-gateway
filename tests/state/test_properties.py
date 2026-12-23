"""Property-based tests for the State layer."""

from hypothesis import given
from hypothesis import strategies as st

from kernel.clock import now_mono
from kernel.errors import ErrorClass
from kernel.identity import RequestId, RouteKey, TenantId
from kernel.types import CircuitState, CircuitStatus, Outcome, WorkloadClass
from state.bus import RouteStateProjector
from state.circuits import InMemoryCircuitRegistry


@st.composite
def outcome_strategy(draw):
    route = draw(
        st.sampled_from(
            [
                RouteKey("p/m1"),
                RouteKey("p/m2"),
                RouteKey("p/m3"),
            ]
        )
    )
    succeeded = draw(st.booleans())
    errs = list(ErrorClass)
    error_class = draw(st.sampled_from(errs)) if not succeeded else None
    latency = draw(st.floats(min_value=0.0, max_value=30.0))
    tokens = draw(st.integers(min_value=0, max_value=100_000))
    cost = draw(st.floats(min_value=0.0, max_value=1.0))
    return Outcome(
        request_id=RequestId("test"),
        tenant=TenantId("default"),
        route=route,
        workload=WorkloadClass.CHAT,
        succeeded=succeeded,
        error_class=str(error_class.value) if error_class else None,
        latency_s=latency,
        prompt_tokens=tokens,
        completion_tokens=tokens // 2,
        cost_usd=cost,
        at=now_mono(),
    )


@st.composite
def error_class_strategy(draw):
    return draw(st.sampled_from(list(ErrorClass)))


@given(st.lists(outcome_strategy(), min_size=1, max_size=200))
def test_projector_handles_any_outcome_sequence(outcomes):
    projector = RouteStateProjector()
    for o in outcomes:
        projector.apply(o)
    # Every key has a finite, in-range state
    for key in projector.all_keys():
        st = projector.get(key, _closed_default())
        assert 0 < st.success_posterior.mean < 1
        assert st.latency_ewma_s >= 0


@given(error_class_strategy())
def test_circuit_handles_any_single_failure(err):
    reg = InMemoryCircuitRegistry()
    reg.record_failure(RouteKey("p/m"), err, now_mono(), None)
    s = reg.status(RouteKey("p/m"))
    if err.opens_circuit:
        assert s.state == CircuitState.OPEN
    else:
        assert s.state == CircuitState.CLOSED


def _closed_default() -> CircuitStatus:
    return CircuitStatus(
        state=CircuitState.CLOSED,
        open_until=None,
        reason=None,
        consecutive_opens=0,
        last_close_attempt=None,
    )
