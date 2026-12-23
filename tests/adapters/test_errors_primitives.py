"""Tests for effects/adapters/_errors.py shared classification primitives.

These are the low-level building blocks every adapter's error path depends on,
so they get their own focused coverage (the adapter-level tests in
test_error_classification.py exercise the higher-level glue)."""

from __future__ import annotations

import httpx
import pytest

from effects.adapters._errors import (
    ErrorFields,
    classify_status_only,
    extract_body_excerpt,
    extract_error_fields,
    make_classified,
    parse_retry_after,
    parse_telemetry,
)
from kernel.errors import ErrorClass
from kernel.telemetry import TelemetryProfile, UpstreamTelemetry

# ---------------------------------------------------------------------------
# parse_retry_after
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("headers", "expected_seconds"),
    [
        ({"retry-after": "30"}, 30.0),
        ({"retry-after": "30.5"}, 30.5),
        ({"retry-after": "Wed, 21 Oct 2015 07:28:00 GMT"}, 0.0),  # past -> clamped
        ({"x-ratelimit-reset": "100"}, 100.0),
        ({"x-ratelimit-reset-requests": "1.5s"}, 1.5),
    ],
)
def test_parse_retry_after_known_headers(headers, expected_seconds):
    result = parse_retry_after(httpx.Headers(headers))
    assert result is not None
    assert float(result) == pytest.approx(expected_seconds, abs=1.0)


def test_parse_retry_after_numeric_seconds_are_positive():
    # A small future epoch reset is interpreted as seconds.
    result = parse_retry_after(httpx.Headers({"x-ratelimit-reset": "45"}))
    assert result is not None
    assert float(result) == pytest.approx(45.0, abs=1.0)


def test_parse_retry_after_unknown_returns_none():
    assert parse_retry_after(httpx.Headers({"content-type": "application/json"})) is None


def test_parse_retry_after_garbage_is_safe():
    assert parse_retry_after(httpx.Headers({"retry-after": "not-a-number"})) is None
    assert parse_retry_after(httpx.Headers({"x-ratelimit-reset": "abc"})) is None


def test_parse_retry_after_epoch_reset_is_future_seconds():
    import time

    future = time.time() + 120.0
    result = parse_retry_after(httpx.Headers({"x-ratelimit-reset": str(int(future))}))
    assert result is not None
    assert float(result) == pytest.approx(120.0, abs=5.0)


# ---------------------------------------------------------------------------
# _parse_duration_string (indirectly) + explicit cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1.5s", 1.5),
        ("2m30s", 150.0),
        ("1h", 3600.0),
        ("30s", 30.0),
    ],
)
def test_duration_strings(value, expected):
    # x-ratelimit-reset-requests uses this parser; exercise it through the public API.
    result = parse_retry_after(httpx.Headers({"x-ratelimit-reset-requests": value}))
    assert result is not None
    assert float(result) == pytest.approx(expected, abs=1e-6)


def test_duration_string_invalid_returns_none():
    result = parse_retry_after(httpx.Headers({"x-ratelimit-reset-tokens": "abc"}))
    assert result is None


# ---------------------------------------------------------------------------
# extract_error_fields
# ---------------------------------------------------------------------------


def test_extract_error_fields_openai_shape():
    fields = extract_error_fields('{"error":{"code":401,"type":"invalid_api_key","message":"bad"}}')
    assert fields.code == "401"
    assert fields.type == "invalid_api_key"
    assert fields.message == "bad"
    assert fields.status_in_body == 401


def test_extract_error_fields_error_string():
    fields = extract_error_fields('{"error":"something broke"}')
    assert fields.code == ""
    assert fields.message == "something broke"


def test_extract_error_fields_detail_string():
    fields = extract_error_fields('{"detail":"validation failed"}')
    assert fields.message == "validation failed"


def test_extract_error_fields_non_json():
    fields = extract_error_fields("this is not json")
    assert fields == ErrorFields(code="", type="", message="", status_in_body=None)


def test_extract_error_fields_json_array():
    fields = extract_error_fields("[1,2,3]")
    assert fields == ErrorFields(code="", type="", message="", status_in_body=None)


# ---------------------------------------------------------------------------
# classify_status_only
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (400, ErrorClass.BAD_REQUEST),
        (401, ErrorClass.AUTH_INVALID),
        (402, ErrorClass.PAYMENT_REQUIRED),
        (403, ErrorClass.PROVIDER_BLOCKED),
        (404, ErrorClass.MODEL_GONE),
        (410, ErrorClass.MODEL_GONE),
        (413, ErrorClass.CONTEXT_OVERFLOW),
        (429, ErrorClass.RATE_LIMITED),
        (500, ErrorClass.UPSTREAM_5XX),
        (503, ErrorClass.UPSTREAM_5XX),
        (418, ErrorClass.UNKNOWN),
    ],
)
def test_classify_status_only(status, expected):
    assert classify_status_only(status) == expected


# ---------------------------------------------------------------------------
# extract_body_excerpt + make_classified
# ---------------------------------------------------------------------------


def test_extract_body_excerpt_truncates():
    resp = httpx.Response(500, content=("x" * 2000).encode())
    assert len(extract_body_excerpt(resp)) == 1000


def test_extract_body_excerpt_none_safe():
    assert extract_body_excerpt(None) == ""


def test_make_classified_truncates_messages():
    err = make_classified(
        ErrorClass.RATE_LIMITED,
        "A" * 500,
        "B" * 500,
        None,
    )
    assert err.message == "A" * 200
    assert err.provider_message == "B" * 200
    assert err.cls == ErrorClass.RATE_LIMITED


def test_make_classified_falls_back_to_class_value():
    err = make_classified(ErrorClass.AUTH_INVALID, "", "", None)
    assert err.message == ErrorClass.AUTH_INVALID.value


# ---------------------------------------------------------------------------
# parse_telemetry
# ---------------------------------------------------------------------------


def test_parse_telemetry_returns_upstream_telemetry():
    headers = httpx.Headers(
        {
            "x-ratelimit-remaining": "10",
            "x-ratelimit-limit": "100",
        }
    )
    result = parse_telemetry(headers, TelemetryProfile.OPENAI_STANDARD, 200)
    assert isinstance(result, UpstreamTelemetry)
