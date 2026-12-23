import dataclasses

from kernel.clock import duration
from kernel.errors import ClassifiedError, ErrorClass, GatewayError


def test_transient_classes_are_transient() -> None:
    for ec in [
        ErrorClass.TIMEOUT,
        ErrorClass.CONNECTION,
        ErrorClass.RATE_LIMITED,
        ErrorClass.UPSTREAM_5XX,
    ]:
        assert ec.is_transient
        assert not ec.is_permanent
        assert not ec.is_capability_mismatch


def test_capability_mismatch_does_not_open_time_circuit() -> None:
    for ec in [
        ErrorClass.CONTEXT_OVERFLOW,
        ErrorClass.TOOL_UNSUPPORTED,
        ErrorClass.JSON_VIOLATED,
        ErrorClass.SCHEMA_INVALID,
        ErrorClass.BAD_REQUEST,
    ]:
        assert ec.is_capability_mismatch
        assert ec.default_cooldown_s == 30.0


def test_permanent_classes_long_cooldown() -> None:
    for ec in [
        ErrorClass.AUTH_INVALID,
        ErrorClass.PAYMENT_REQUIRED,
        ErrorClass.MODEL_GONE,
        ErrorClass.PROVIDER_BLOCKED,
    ]:
        assert ec.is_permanent
        assert ec.default_cooldown_s >= 600.0


def test_tenant_admission_does_not_reach_adapter() -> None:
    for ec in [ErrorClass.BUDGET_EXCEEDED, ErrorClass.POLICY_DENIED]:
        assert ec.is_tenant_admission


def test_content_policy_and_circuit_open_flags() -> None:
    assert ErrorClass.CONTENT_FILTERED.is_content_policy
    assert ErrorClass.TIMEOUT.opens_circuit
    assert not ErrorClass.CONTEXT_OVERFLOW.opens_circuit


def test_gateway_error_str() -> None:
    cause = ClassifiedError(cls=ErrorClass.TIMEOUT, message="slow")
    err = GatewayError(status=504, detail="upstream timeout", cause=cause)
    assert str(err) == "[504] upstream timeout"
    assert str(cause) == "timeout: slow"


def test_classified_error_is_dataclass() -> None:
    err = ClassifiedError(cls=ErrorClass.TIMEOUT, message="x")
    assert dataclasses.is_dataclass(err)


def test_classified_error_str_truncates_long_messages() -> None:
    err = ClassifiedError(
        cls=ErrorClass.UNKNOWN,
        message="x" * 1000,
        provider_message="y" * 1000,
    )
    s = str(err)
    assert "x" in s and "y" in s
    assert len(s) < 600


def test_retry_after_is_duration_type() -> None:
    err = ClassifiedError(
        cls=ErrorClass.RATE_LIMITED,
        message="slow down",
        retry_after=duration(5.0),
    )
    assert err.retry_after is not None
    assert float(err.retry_after) == 5.0
