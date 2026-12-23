"""Shared HTTP error classification primitives."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Final

import httpx

from kernel.clock import Duration, duration, now_mono, now_wall
from kernel.errors import ClassifiedError, ErrorClass
from kernel.telemetry import TelemetryParser, TelemetryProfile, UpstreamTelemetry

__all__ = [
    "ErrorFields",
    "classify_status_only",
    "extract_body_excerpt",
    "extract_error_fields",
    "make_classified",
    "parse_retry_after",
    "parse_telemetry",
]

_MAX_BODY: Final[int] = 1000


def parse_retry_after(headers: httpx.Headers) -> Duration | None:
    """Parse Retry-After and common rate-limit reset headers."""
    retry_after = headers.get("retry-after")
    if retry_after:
        retry_after = retry_after.strip()
        if retry_after.replace(".", "", 1).isdigit():
            try:
                return duration(float(retry_after))
            except ValueError:
                pass
        try:
            parsed = parsedate_to_datetime(retry_after)
            return duration(max(0.0, parsed.timestamp() - time.time()))
        except (TypeError, ValueError):
            pass

    reset = headers.get("x-ratelimit-reset")
    if reset:
        try:
            value = float(reset)
            return duration(max(0.0, value - time.time()) if value > 1e9 else max(0.0, value))
        except ValueError:
            pass

    for key in ("x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
        reset = headers.get(key)
        if reset:
            seconds = _parse_duration_string(reset)
            if seconds is not None:
                return duration(seconds)

    return None


def parse_telemetry(
    headers: httpx.Headers,
    profile: TelemetryProfile,
    status_code: int,
) -> UpstreamTelemetry:
    return TelemetryParser.parse(
        profile,
        headers,
        status_code,
        now_mono(),
        now_wall(),
    )


def _parse_duration_string(value: str) -> float | None:
    """Parse duration strings such as '1.5s', '2m30s', and '1h'."""
    value = value.strip().lower()
    total = 0.0
    number = ""
    for char in value:
        if char.isdigit() or char == ".":
            number += char
        elif char == "s" and number:
            try:
                total += float(number)
            except ValueError:
                return None
            number = ""
        elif char == "m" and number:
            try:
                total += float(number) * 60.0
            except ValueError:
                return None
            number = ""
        elif char == "h" and number:
            try:
                total += float(number) * 3600.0
            except ValueError:
                return None
            number = ""
        elif char.isspace():
            continue
        else:
            return None
    return total if total > 0.0 else None


def extract_body_excerpt(response: httpx.Response) -> str:
    """Return a truncated body excerpt for error messages."""
    try:
        return response.text[:_MAX_BODY] if response is not None else ""
    except (UnicodeDecodeError, LookupError, ValueError):
        return ""


@dataclass(frozen=True, slots=True)
class ErrorFields:
    code: str
    type: str
    message: str
    status_in_body: int | None


def extract_error_fields(body_text: str) -> ErrorFields:
    """Parse common JSON error shapes."""
    if not body_text.strip().startswith("{"):
        return ErrorFields(code="", type="", message="", status_in_body=None)
    try:
        data = json.loads(body_text)
    except (json.JSONDecodeError, ValueError):
        return ErrorFields(code="", type="", message="", status_in_body=None)
    if not isinstance(data, dict):
        return ErrorFields(code="", type="", message="", status_in_body=None)

    error = data.get("error")
    if isinstance(error, dict):
        code = error.get("code")
        return ErrorFields(
            code=str(code).lower() if code is not None else "",
            type=str(error.get("type", "")).lower(),
            message=str(error.get("message", "")),
            status_in_body=code if isinstance(code, int) else None,
        )
    if isinstance(error, str):
        return ErrorFields(code="", type="", message=error, status_in_body=None)

    detail = data.get("detail")
    if isinstance(detail, str):
        return ErrorFields(code="", type="", message=detail, status_in_body=None)

    return ErrorFields(code="", type="", message="", status_in_body=None)


def classify_status_only(status: int) -> ErrorClass:
    """Coarse fallback when no provider-specific signal is available."""
    if status == 400:
        return ErrorClass.BAD_REQUEST
    if status == 401:
        return ErrorClass.AUTH_INVALID
    if status == 402:
        return ErrorClass.PAYMENT_REQUIRED
    if status == 403:
        return ErrorClass.PROVIDER_BLOCKED
    if status in (404, 410):
        return ErrorClass.MODEL_GONE
    if status == 413:
        return ErrorClass.CONTEXT_OVERFLOW
    if status == 429:
        return ErrorClass.RATE_LIMITED
    if 500 <= status < 600:
        return ErrorClass.UPSTREAM_5XX
    return ErrorClass.UNKNOWN


def make_classified(
    cls: ErrorClass,
    body_excerpt: str,
    provider_msg: str,
    retry_after: Duration | None,
    telemetry: UpstreamTelemetry | None = None,
) -> ClassifiedError:
    """Build a ClassifiedError with truncated messages."""
    return ClassifiedError(
        cls=cls,
        message=body_excerpt[:200] if body_excerpt else cls.value,
        provider_message=provider_msg[:200] if provider_msg else None,
        retry_after=retry_after,
        telemetry=telemetry,
    )
