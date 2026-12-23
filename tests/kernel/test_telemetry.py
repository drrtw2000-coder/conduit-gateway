import httpx

from kernel.clock import Monotonic, WallTime
from kernel.telemetry import TelemetryParser, TelemetryProfile, UpstreamTelemetry

_MONO = Monotonic(1000.0)
_WALL = WallTime(2000.0)


def _parse(profile, headers):
    return TelemetryParser.parse(profile, httpx.Headers(headers), 200, _MONO, _WALL)


def test_cerebras_mixed_populates_day_fields_and_leaves_minute_requests_none():
    tel = _parse(
        TelemetryProfile.CEREBRAS_MIXED,
        {
            "x-ratelimit-remaining-requests-day": "5000",
            "x-ratelimit-limit-requests-day": "10000",
            "x-ratelimit-reset-requests-day": "12.5",
            "x-ratelimit-remaining-tokens-minute": "90000",
            "x-ratelimit-limit-tokens-minute": "100000",
            "x-ratelimit-reset-tokens-minute": "30.0",
        },
    )
    assert tel.remaining_requests_day == 5000
    assert tel.limit_requests_day == 10000
    assert tel.reset_requests_day_mono == Monotonic(1012.5)
    assert tel.remaining_requests is None
    assert tel.limit_requests is None
    assert tel.reset_requests_mono is None
    assert tel.remaining_tokens == 90000
    assert tel.limit_tokens == 100000
    assert tel.reset_tokens_mono == Monotonic(1030.0)
    assert tel.is_empty is False


def test_cerebras_day_only_payload_is_not_empty():
    tel = _parse(
        TelemetryProfile.CEREBRAS_MIXED,
        {
            "x-ratelimit-remaining-requests-day": "9999",
            "x-ratelimit-limit-requests-day": "10000",
        },
    )
    assert tel.remaining_requests_day == 9999
    assert tel.remaining_tokens is None
    assert tel.remaining_requests is None
    assert tel.retry_after_mono is None
    assert tel.is_empty is False


def test_is_empty_true_when_all_none():
    assert UpstreamTelemetry().is_empty is True


def test_is_empty_false_when_only_retry_after_set():
    # retry_after is a non-empty signal (it's a backoff hint).
    tel = _parse(TelemetryProfile.OPENAI_STANDARD, {"retry-after": "5"})
    assert tel.retry_after_mono is not None
    assert tel.is_empty is False


def test_is_empty_false_when_only_day_field_set():
    # Critical: a day-only payload (Cerebras) must NOT be treated as empty,
    # otherwise sync_from_telemetry / sync_headers skip it and C2 silently no-ops.
    tel = UpstreamTelemetry(remaining_requests_day=100)
    assert tel.is_empty is False
