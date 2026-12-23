from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime
from email.utils import parsedate_to_datetime
from enum import StrEnum
from typing import Final

import httpx

from kernel.clock import Monotonic, WallTime

log = logging.getLogger(__name__)


class TelemetryProfile(StrEnum):
    OPENAI_STANDARD = "openai_standard"
    ANTHROPIC_ISO = "anthropic_iso"
    GROQ_MIXED = "groq_mixed"
    MISTRAL_STANDARD = "mistral_standard"
    IETF_DRAFT = "ietf_draft"
    GEMINI_BLIND = "gemini_blind"
    TOGETHER_DYNAMIC = "together_dynamic"
    CEREBRAS_MIXED = "cerebras_mixed"
    DEEPINFRA_CONCURRENCY = "deepinfra_concurrency"
    FIREWORKS_TPS = "fireworks_tps"
    SAMBANOVA_MIXED = "sambanova_mixed"
    GITHUB_MODELS = "github_models"
    COHERE_STANDARD = "cohere_standard"
    OPENROUTER_PROXY = "openrouter_proxy"
    NONE = "none"


@dataclass(frozen=True, slots=True)
class UpstreamTelemetry:
    remaining_requests: int | None = None
    limit_requests: int | None = None
    reset_requests_mono: Monotonic | None = None
    remaining_tokens: int | None = None
    limit_tokens: int | None = None
    reset_tokens_mono: Monotonic | None = None
    remaining_concurrency: int | None = None
    limit_concurrency: int | None = None
    retry_after_mono: Monotonic | None = None
    remaining_requests_day: int | None = None
    limit_requests_day: int | None = None
    reset_requests_day_mono: Monotonic | None = None

    @property
    def is_empty(self) -> bool:
        return not (
            self.remaining_requests is not None
            or self.remaining_tokens is not None
            or self.remaining_concurrency is not None
            or self.retry_after_mono is not None
            or self.remaining_requests_day is not None
        )


_DURATION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:(?P<h>\d+)h)?(?:(?P<m>\d+)m)?(?:(?P<s>\d+(?:\.\d+)?)s)?(?:(?P<ms>\d+)ms)?"
)


def _parse_int(val: str | None) -> int | None:
    if not val:
        return None
    try:
        return int(val)
    except ValueError:
        return None


def _parse_float(val: str | None) -> float | None:
    if not val:
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _parse_duration_to_seconds(val: str) -> float | None:
    if not val:
        return None
    val = val.strip().lower()
    try:
        return float(val)
    except ValueError:
        pass
    m = _DURATION_RE.fullmatch(val)
    if not m:
        return None
    total = 0.0
    if m.group("h"):
        total += int(m.group("h")) * 3600
    if m.group("m"):
        total += int(m.group("m")) * 60
    if m.group("s"):
        total += float(m.group("s"))
    if m.group("ms"):
        total += int(m.group("ms")) / 1000.0
    return total if total > 0 else None


def _parse_iso8601_to_wall(val: str) -> WallTime | None:
    if not val:
        return None
    try:
        if val.endswith("Z"):
            val = val[:-1] + "+00:00"
        dt = datetime.fromisoformat(val)
        return WallTime(dt.timestamp())
    except (ValueError, TypeError, OverflowError):
        return None


def _parse_http_date_to_wall(val: str) -> WallTime | None:
    if not val:
        return None
    try:
        dt = parsedate_to_datetime(val)
        return WallTime(dt.timestamp())
    except (ValueError, TypeError, OverflowError):
        return None


def _parse_ietf_ratelimit(val: str) -> tuple[int | None, int | None, float | None]:
    if not val:
        return None, None, None
    limit = rem = reset_s = None
    if "r=" in val and "t=" in val:
        m1 = re.search(r"r=(\d+)", val)
        if m1:
            rem = int(m1.group(1))
        m2 = re.search(r"t=(\d+)", val)
        if m2:
            reset_s = float(m2.group(1))
    for key, attr in (("limit", "limit"), ("remaining", "rem"), ("reset", "reset_s")):
        m = re.search(rf"{key}=(\d+)", val, re.IGNORECASE)
        if m:
            if attr == "limit":
                limit = int(m.group(1))
            elif attr == "rem":
                rem = int(m.group(1))
            else:
                reset_s = float(m.group(1))
    return limit, rem, reset_s


class TelemetryParser:
    @staticmethod
    def parse(
        profile: TelemetryProfile,
        headers: httpx.Headers,
        status_code: int,
        current_mono: Monotonic,
        current_wall: WallTime,
    ) -> UpstreamTelemetry:
        retry_after_mono = None
        retry_raw = headers.get("retry-after")
        if retry_raw:
            retry_s = _parse_duration_to_seconds(retry_raw)
            if retry_s is None:
                retry_wall = _parse_http_date_to_wall(retry_raw)
                if retry_wall is not None:
                    delta = float(retry_wall) - float(current_wall)
                    if delta > 0:
                        retry_s = delta
            if retry_s is not None:
                retry_after_mono = Monotonic(float(current_mono) + retry_s)
        if profile == TelemetryProfile.NONE or profile == TelemetryProfile.GEMINI_BLIND:
            return UpstreamTelemetry(retry_after_mono=retry_after_mono)

        def _rel_mono(seconds: float | None) -> Monotonic | None:
            return Monotonic(float(current_mono) + seconds) if seconds is not None else None

        def _epoch_mono(epoch: float | None) -> Monotonic | None:
            return (
                Monotonic(float(current_mono) + (epoch - float(current_wall)))
                if epoch is not None
                else None
            )

        rem_req = lim_req = res_req = None
        rem_tok = lim_tok = res_tok = None
        rem_con = lim_con = None
        rem_req_day = lim_req_day = res_req_day = None
        try:
            if profile in (TelemetryProfile.OPENAI_STANDARD, TelemetryProfile.COHERE_STANDARD):
                rem_req = _parse_int(headers.get("x-ratelimit-remaining-requests"))
                lim_req = _parse_int(headers.get("x-ratelimit-limit-requests"))
                res_req = _rel_mono(
                    _parse_duration_to_seconds(headers.get("x-ratelimit-reset-requests"))
                )
                rem_tok = _parse_int(headers.get("x-ratelimit-remaining-tokens"))
                lim_tok = _parse_int(headers.get("x-ratelimit-limit-tokens"))
                res_tok = _rel_mono(
                    _parse_duration_to_seconds(headers.get("x-ratelimit-reset-tokens"))
                )
            elif profile == TelemetryProfile.ANTHROPIC_ISO:
                rem_req = _parse_int(headers.get("anthropic-ratelimit-requests-remaining"))
                lim_req = _parse_int(headers.get("anthropic-ratelimit-requests-limit"))
                rem_tok = _parse_int(headers.get("anthropic-ratelimit-tokens-remaining"))
                lim_tok = _parse_int(headers.get("anthropic-ratelimit-tokens-limit"))
                provider_date_wall = _parse_http_date_to_wall(headers.get("date"))
                if provider_date_wall is not None:
                    req_wall = _parse_iso8601_to_wall(
                        headers.get("anthropic-ratelimit-requests-reset")
                    )
                    if req_wall:
                        res_req = Monotonic(
                            float(current_mono) + (float(req_wall) - float(provider_date_wall))
                        )
                    tok_wall = _parse_iso8601_to_wall(
                        headers.get("anthropic-ratelimit-tokens-reset")
                    )
                    if tok_wall:
                        res_tok = Monotonic(
                            float(current_mono) + (float(tok_wall) - float(provider_date_wall))
                        )
                else:
                    res_req = _epoch_mono(
                        float(
                            _parse_iso8601_to_wall(
                                headers.get("anthropic-ratelimit-requests-reset")
                            )
                            or 0
                        )
                    )
                    res_tok = _epoch_mono(
                        float(
                            _parse_iso8601_to_wall(headers.get("anthropic-ratelimit-tokens-reset"))
                            or 0
                        )
                    )
            elif profile == TelemetryProfile.GROQ_MIXED:
                rem_req = _parse_int(headers.get("x-ratelimit-remaining-requests"))
                lim_req = _parse_int(headers.get("x-ratelimit-limit-requests"))
                res_req = _rel_mono(
                    _parse_duration_to_seconds(headers.get("x-ratelimit-reset-requests"))
                )
                rem_tok = _parse_int(headers.get("x-ratelimit-remaining-tokens"))
                lim_tok = _parse_int(headers.get("x-ratelimit-limit-tokens"))
                res_tok = _rel_mono(
                    _parse_duration_to_seconds(headers.get("x-ratelimit-reset-tokens"))
                )
            elif profile in (TelemetryProfile.MISTRAL_STANDARD, TelemetryProfile.SAMBANOVA_MIXED):
                rem_req = _parse_int(headers.get("x-ratelimit-remaining-requests"))
                lim_req = _parse_int(headers.get("x-ratelimit-limit-requests"))
                res_req = _rel_mono(_parse_float(headers.get("x-ratelimit-reset-requests")))
                rem_tok = _parse_int(headers.get("x-ratelimit-remaining-tokens"))
                lim_tok = _parse_int(headers.get("x-ratelimit-limit-tokens"))
                res_tok = _rel_mono(_parse_float(headers.get("x-ratelimit-reset-tokens")))
            elif profile == TelemetryProfile.IETF_DRAFT:
                rl_header = headers.get("ratelimit") or headers.get("RateLimit")
                if rl_header:
                    lim_req, rem_req, s = _parse_ietf_ratelimit(rl_header)
                    res_req = _rel_mono(s)
            elif profile == TelemetryProfile.TOGETHER_DYNAMIC:
                res_req = _rel_mono(_parse_float(headers.get("x-ratelimit-reset")))
            elif profile == TelemetryProfile.CEREBRAS_MIXED:
                rem_req_day = _parse_int(headers.get("x-ratelimit-remaining-requests-day"))
                lim_req_day = _parse_int(headers.get("x-ratelimit-limit-requests-day"))
                res_req_day = _rel_mono(_parse_float(headers.get("x-ratelimit-reset-requests-day")))
                rem_tok = _parse_int(headers.get("x-ratelimit-remaining-tokens-minute"))
                lim_tok = _parse_int(headers.get("x-ratelimit-limit-tokens-minute"))
                res_tok = _rel_mono(_parse_float(headers.get("x-ratelimit-reset-tokens-minute")))
            elif profile == TelemetryProfile.DEEPINFRA_CONCURRENCY:
                rem_con = _parse_int(headers.get("x-ratelimit-remaining"))
                lim_con = _parse_int(headers.get("x-ratelimit-limit"))
                res_req = _epoch_mono(_parse_float(headers.get("x-ratelimit-reset")))
            elif profile == TelemetryProfile.GITHUB_MODELS:
                rem_req = _parse_int(headers.get("x-ratelimit-remaining"))
                lim_req = _parse_int(headers.get("x-ratelimit-limit"))
                res_req = _epoch_mono(_parse_float(headers.get("x-ratelimit-reset")))
        except Exception as exc:
            log.warning("Telemetry parsing failed for profile %s: %s", profile, exc)
        return UpstreamTelemetry(
            remaining_requests=rem_req,
            limit_requests=lim_req,
            reset_requests_mono=res_req,
            remaining_tokens=rem_tok,
            limit_tokens=lim_tok,
            reset_tokens_mono=res_tok,
            remaining_concurrency=rem_con,
            limit_concurrency=lim_con,
            retry_after_mono=retry_after_mono,
            remaining_requests_day=rem_req_day,
            limit_requests_day=lim_req_day,
            reset_requests_day_mono=res_req_day,
        )
