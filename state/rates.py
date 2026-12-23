"""
RateLimiter: per-rate_limit_group token bucket + RPM/TPM/RPD windows.

Owns NO per-key state. The token bucket is shared by all providers in the same
rate_limit_group, and upstream telemetry can force the shared tracker to match
the provider's absolute reset state.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Final

import httpx

from kernel.clock import Monotonic, as_seconds, now_mono, now_wall, remaining
from kernel.errors import ClassifiedError, ErrorClass
from kernel.identity import ModelName, ProviderName
from kernel.telemetry import TelemetryParser, TelemetryProfile, UpstreamTelemetry

__all__ = [
    "InMemoryRateLimiter",
    "ProviderLimits",
    "ProviderRateConfig",
    "RateLimitsConfig",
]

log = logging.getLogger(__name__)

_MINUTE: Final[float] = 60.0
_DAY: Final[float] = 86_400.0


def _req_count(seed: int, seed_ts: float, dq: deque, window: float, now_s: float) -> int:
    s = seed if (seed and now_s - seed_ts < window) else 0
    return s + len(dq)


@dataclass(frozen=True, slots=True)
class ProviderLimits:
    rpm: int | None = None
    tpm: int | None = None
    rpd: int | None = None
    tpd: int | None = None
    scope: str = "shared"  # "per_key" opts a provider into per-key tracker splitting

    @property
    def is_empty(self) -> bool:
        return not any((self.rpm, self.tpm, self.rpd, self.tpd))


RateLimitsConfig = ProviderLimits


@dataclass(frozen=True, slots=True)
class ProviderRateConfig:
    provider: ProviderName
    rate_per_sec: float
    burst: int
    limits: ProviderLimits = field(default_factory=ProviderLimits)
    model_limits: dict[ModelName, ProviderLimits] = field(default_factory=dict)
    rate_limit_group: str | None = None
    concurrency_limit: int | None = None
    telemetry_profile: TelemetryProfile = TelemetryProfile.NONE

    @property
    def effective_group(self) -> str:
        return self.rate_limit_group or str(self.provider)


@dataclass(slots=True)
class _Grant:
    """Self-unwinding handle returned by ``InMemoryRateLimiter.acquire``.

    The lease layer (BudgetService) must unwind this grant if the downstream
    sem.acquire() fails (timeout or cancellation). Cancellation in the
    internal ``await asyncio.sleep(wait_s)`` self-unwinds before propagating,
    so the budgets layer never sees a leaked reservation in that path.
    """

    provider: ProviderName
    _bucket: _Bucket | None = None
    _tracker: _LimitTracker | None = None
    _took_token: bool = False
    _reserved_window: bool = False
    _done: bool = False

    async def unwind(self) -> None:
        """Exact rollback of this grant. Idempotent.

        Window unwind precision: ``unrecord_request()`` pops the newest window
        entry; if other coroutines recorded between our reservation and the
        unwind, we pop *a* recent entry rather than *ours*. Entries differ
        only by sub-millisecond timestamps, so window math is unaffected.
        """
        if self._done or self._bucket is None:
            return
        self._done = True
        if self._took_token:
            async with self._bucket.lock:
                now_s = float(now_mono())
                elapsed = max(0.0, now_s - self._bucket.last_refill)
                self._bucket.tokens = min(
                    self._bucket.burst,
                    self._bucket.tokens + elapsed * self._bucket.rate,
                )
                self._bucket.last_refill = now_s
                self._bucket.tokens = min(self._bucket.burst, self._bucket.tokens + 1.0)
        if self._reserved_window:
            self._tracker.unrecord_request()


@dataclass(slots=True)
class _Bucket:
    rate: float
    burst: float
    tokens: float
    last_refill: float
    lock: asyncio.Lock


@dataclass(slots=True)
class _LimitTracker:
    limits: ProviderLimits
    req_min: deque[float] = field(default_factory=deque)
    req_day: deque[float] = field(default_factory=deque)
    tok_min: deque[tuple[float, int]] = field(default_factory=deque)
    tok_day: deque[tuple[float, int]] = field(default_factory=deque)
    concurrency_limit: int | None = None
    abs_reset_req_min: Monotonic | None = None
    abs_reset_tok_min: Monotonic | None = None
    abs_reset_req_day: Monotonic | None = None

    # O(1) running counters to prevent O(N) deque summation
    current_tok_min: int = 0
    current_tok_day: int = 0

    req_min_seed: int = 0
    req_min_seed_ts: float = 0.0
    req_day_seed: int = 0
    req_day_seed_ts: float = 0.0

    def prune(self, now_s: float) -> None:
        if self.req_min_seed and now_s - self.req_min_seed_ts >= _MINUTE:
            self.req_min_seed = 0
            self.req_min_seed_ts = 0.0
        if self.req_day_seed and now_s - self.req_day_seed_ts >= _DAY:
            self.req_day_seed = 0
            self.req_day_seed_ts = 0.0

        while self.req_min and now_s - self.req_min[0] >= _MINUTE:
            self.req_min.popleft()
        while self.req_day and now_s - self.req_day[0] >= _DAY:
            self.req_day.popleft()

        while self.tok_min and now_s - self.tok_min[0][0] >= _MINUTE:
            _, tokens = self.tok_min.popleft()
            self.current_tok_min -= tokens

        while self.tok_day and now_s - self.tok_day[0][0] >= _DAY:
            _, tokens = self.tok_day.popleft()
            self.current_tok_day -= tokens

    def record_request(self, now_s: float) -> None:
        self.req_min.append(now_s)
        self.req_day.append(now_s)

    def unrecord_request(self) -> None:
        if self.req_min:
            self.req_min.pop()
        elif self.req_min_seed > 0:
            self.req_min_seed -= 1
        if self.req_day:
            self.req_day.pop()
        elif self.req_day_seed > 0:
            self.req_day_seed -= 1

    def record_tokens(self, now_s: float, tokens: int) -> None:
        if tokens <= 0:
            return
        self.tok_min.append((now_s, tokens))
        self.tok_day.append((now_s, tokens))
        self.current_tok_min += tokens
        self.current_tok_day += tokens

    def sync_telemetry(self, tel: UpstreamTelemetry, now_mono: Monotonic) -> None:
        now_s = float(now_mono)

        if tel.retry_after_mono is not None:
            if self.limits.rpm:
                self.req_min.clear()
                self.req_min_seed = self.limits.rpm
                self.req_min_seed_ts = now_s
            if self.limits.tpm:
                self.tok_min = deque([(now_s, self.limits.tpm)])
                self.current_tok_min = self.limits.tpm
            self.abs_reset_req_min = tel.retry_after_mono
            self.abs_reset_tok_min = tel.retry_after_mono
            return

        if tel.remaining_requests is not None:
            limit = tel.limit_requests or self.limits.rpm
            if limit:
                used = max(0, limit - tel.remaining_requests)
                self.req_min.clear()
                self.req_min_seed = used
                self.req_min_seed_ts = now_s
            if tel.reset_requests_mono is not None:
                self.abs_reset_req_min = tel.reset_requests_mono

        if tel.remaining_requests_day is not None:
            limit = tel.limit_requests_day or self.limits.rpd
            if limit:
                used = max(0, limit - tel.remaining_requests_day)
                self.req_day.clear()
                self.req_day_seed = used
                self.req_day_seed_ts = now_s
            if tel.reset_requests_day_mono is not None:
                self.abs_reset_req_day = tel.reset_requests_day_mono

        if tel.remaining_tokens is not None:
            limit = tel.limit_tokens or self.limits.tpm
            if limit:
                used_tokens = max(0, limit - tel.remaining_tokens)
                self.tok_min.clear()
                self.current_tok_min = 0
                if used_tokens > 0:
                    self.tok_min.append((now_s, used_tokens))
                    self.current_tok_min = used_tokens
            if tel.reset_tokens_mono is not None:
                self.abs_reset_tok_min = tel.reset_tokens_mono

    def wait_time_for_window(self, now_s: float) -> float:
        self.prune(now_s)
        limits = self.limits

        effective_req_min = _req_count(
            self.req_min_seed,
            self.req_min_seed_ts,
            self.req_min,
            _MINUTE,
            now_s,
        )
        if limits.rpm and effective_req_min >= limits.rpm:
            if self.abs_reset_req_min is not None:
                return max(0.0, float(self.abs_reset_req_min) - now_s)
            oldest = self.req_min_seed_ts if self.req_min_seed else self.req_min[0]
            return max(0.0, (oldest + _MINUTE) - now_s)

        if limits.tpm:
            if self.current_tok_min >= limits.tpm:
                if self.abs_reset_tok_min is not None:
                    return max(0.0, float(self.abs_reset_tok_min) - now_s)
                return max(0.0, (self.tok_min[0][0] + _MINUTE) - now_s)

        effective_req_day = _req_count(
            self.req_day_seed,
            self.req_day_seed_ts,
            self.req_day,
            _DAY,
            now_s,
        )
        if limits.rpd and effective_req_day >= limits.rpd:
            if self.abs_reset_req_day is not None:
                return max(0.0, float(self.abs_reset_req_day) - now_s)
            oldest = self.req_day_seed_ts if self.req_day_seed else self.req_day[0]
            return max(0.0, (oldest + _DAY) - now_s)

        return 0.0


class InMemoryRateLimiter:
    def __init__(self, configs: dict[ProviderName, ProviderRateConfig]) -> None:
        self._buckets: dict[str, _Bucket] = {}
        self._trackers: dict[tuple[str, int | None, ModelName | None], _LimitTracker] = {}
        self._model_limits_by_group: dict[str, dict[ModelName, ProviderLimits]] = {}
        self._scope_by_group: dict[str, str] = {}
        self._group_by_provider: dict[ProviderName, str] = {}
        self._profile_by_group: dict[str, TelemetryProfile] = {}

        for provider, cfg in configs.items():
            group = cfg.effective_group
            self._group_by_provider[provider] = group
            self._profile_by_group[group] = cfg.telemetry_profile
            self._model_limits_by_group.setdefault(group, {}).update(cfg.model_limits)
            self._scope_by_group.setdefault(group, cfg.limits.scope)

            if group not in self._buckets:
                now_s = float(now_mono())
                self._buckets[group] = _Bucket(
                    rate=cfg.rate_per_sec,
                    burst=float(cfg.burst),
                    tokens=float(cfg.burst),
                    last_refill=now_s,
                    lock=asyncio.Lock(),
                )
                self._trackers[(group, None, None)] = _LimitTracker(
                    limits=cfg.limits,
                    concurrency_limit=cfg.concurrency_limit,
                )

    def get_scope(self, provider: ProviderName) -> str:
        group = self._group_by_provider.get(provider)
        return self._scope_by_group.get(group, "shared") if group else "shared"

    def _tracker_key(
        self, group: str, key_index: int | None, model: ModelName | None
    ) -> tuple[str, int | None, ModelName | None]:
        scope = self._scope_by_group.get(group, "shared")
        effective_key_index = key_index if scope == "per_key" else None
        limits_map = self._model_limits_by_group.get(group)
        if model is not None and limits_map and model in limits_map:
            return (group, effective_key_index, model)
        return (group, effective_key_index, None)

    def _get_tracker(
        self, group: str, key_index: int | None, model: ModelName | None
    ) -> _LimitTracker:
        """Return (or lazily create) the tracker for the given group+key_index+model."""
        key = self._tracker_key(group, key_index, model)
        tracker = self._trackers.get(key)
        if tracker is None:
            # Model-specific tracker not yet created — build one from model_limits
            fallback = self._trackers.get((group, None, None))
            if fallback is None:
                fallback = _LimitTracker(limits=ProviderLimits())
                self._trackers[(group, None, None)] = fallback
            limits_map = self._model_limits_by_group.get(group, {})
            tracker = _LimitTracker(
                limits=limits_map.get(model, fallback.limits) if model else fallback.limits,
                concurrency_limit=fallback.concurrency_limit,
            )
            self._trackers[key] = tracker
        return tracker

    def get_group(self, provider: ProviderName) -> str:
        return self._group_by_provider.get(provider, str(provider))

    async def acquire(
        self,
        provider: ProviderName,
        deadline: Monotonic,
        model: ModelName | None = None,
        key_index: int | None = None,
    ) -> _Grant:
        group = self._group_by_provider.get(provider)
        if group is None:
            raise ClassifiedError(ErrorClass.UNKNOWN, f"no rate config for {provider}")

        bucket = self._buckets[group]
        tracker = self._get_tracker(group, key_index, model)

        await self._take_token(bucket, deadline)

        # Construct the grant immediately after a successful _take_token so
        # that *any* subsequent failure (window-timeout raise, sleep cancel,
        # downstream sem failure) can unwind it.
        grant = _Grant(provider=provider, _bucket=bucket, _tracker=tracker, _took_token=True)

        now_s = float(now_mono())
        wait_s = tracker.wait_time_for_window(now_s)
        if wait_s > 0.0:
            available_s = as_seconds(remaining(deadline))
            if wait_s > available_s:
                async with bucket.lock:
                    bucket.tokens = min(bucket.burst, bucket.tokens + 1.0)
                raise ClassifiedError(
                    ErrorClass.RATE_LIMITED,
                    (
                        f"{group} window limit exhausted; wait {wait_s:.2f}s "
                        f"> deadline {available_s:.2f}s"
                    ),
                )
            # RESERVE before sleeping: check and record are in the same
            # synchronous block (no await between them), making them atomic
            # in single-threaded asyncio. Other coroutines checking the
            # window will see this reservation immediately.
            tracker.record_request(now_s)
            grant._reserved_window = True
            try:
                await asyncio.sleep(wait_s)
            except BaseException:
                await grant.unwind()
                raise
        else:
            # No wait needed: record immediately (also atomic, no await).
            tracker.record_request(now_s)
            grant._reserved_window = True
        return grant

    def sync_headers(
        self,
        provider: ProviderName,
        headers: httpx.Headers,
        status_code: int,
        model: ModelName | None = None,
        key_index: int | None = None,
    ) -> None:
        group = self._group_by_provider.get(provider)
        if group is None:
            return
        profile = self._profile_by_group.get(group)
        if profile is None:
            return

        tel = TelemetryParser.parse(profile, headers, status_code, now_mono(), now_wall())
        if not tel.is_empty:
            self._get_tracker(group, key_index, model).sync_telemetry(tel, now_mono())

    def record_usage(
        self,
        provider: ProviderName,
        tokens: int,
        model: ModelName | None = None,
        key_index: int | None = None,
    ) -> None:
        group = self._group_by_provider.get(provider)
        if group is None:
            return
        self._get_tracker(group, key_index, model).record_tokens(float(now_mono()), tokens)

    def headroom(
        self, provider: ProviderName, model: ModelName | None = None, key_index: int | None = None
    ) -> float:
        group = self._group_by_provider.get(provider)
        if group is None:
            return 0.0
        scope = self._scope_by_group.get(group, "shared")
        if scope == "per_key" and key_index is None:
            resolved_model = (
                model if (model in self._model_limits_by_group.get(group, {})) else None
            )
            tracked = [
                self._headroom_for(group, k, m)
                for (g, k, m) in list(self._trackers)
                if g == group and k is not None and m == resolved_model
            ]
            # untouched keys are implicitly full headroom; if nothing tracked yet, assume fresh
            return max(tracked) if tracked else 1.0
        return self._headroom_for(group, key_index, model)

    def _headroom_for(self, group: str, key_index: int | None, model: ModelName | None) -> float:
        bucket = self._buckets[group]
        tracker = self._get_tracker(group, key_index, model)

        token_ratio = bucket.tokens / max(1.0, bucket.burst)
        if tracker.limits.is_empty:
            return max(0.0, min(1.0, token_ratio))

        now_s = float(now_mono())
        tracker.prune(now_s)
        worst = 1.0
        limits = tracker.limits
        if limits.rpm:
            effective_req_min = _req_count(
                tracker.req_min_seed,
                tracker.req_min_seed_ts,
                tracker.req_min,
                _MINUTE,
                now_s,
            )
            worst = min(worst, 1.0 - (effective_req_min / limits.rpm))
        if limits.tpm:
            worst = min(
                worst,
                1.0 - (tracker.current_tok_min / limits.tpm),
            )
        if limits.rpd:
            effective_req_day = _req_count(
                tracker.req_day_seed,
                tracker.req_day_seed_ts,
                tracker.req_day,
                _DAY,
                now_s,
            )
            worst = min(worst, 1.0 - (effective_req_day / limits.rpd))
        return max(0.0, min(token_ratio, worst))

    def force_rate_limited(
        self, provider: ProviderName, model: ModelName | None = None, key_index: int | None = None
    ) -> None:
        group = self._group_by_provider.get(provider)
        if group is None:
            return
        tracker = self._get_tracker(group, key_index, model)
        now_s = float(now_mono())
        if tracker.limits.rpm:
            tracker.req_min.clear()
            tracker.req_min_seed = tracker.limits.rpm
            tracker.req_min_seed_ts = now_s
        if tracker.limits.tpm:
            tracker.tok_min = deque([(now_s, tracker.limits.tpm)])
            tracker.current_tok_min = tracker.limits.tpm
        if tracker.limits.rpd:
            tracker.req_day.clear()
            tracker.req_day_seed = tracker.limits.rpd
            tracker.req_day_seed_ts = now_s

    def sync_from_telemetry(
        self,
        group: str,
        telemetry: UpstreamTelemetry,
        model: ModelName | None = None,
        key_index: int | None = None,
    ) -> None:
        if not telemetry.is_empty:
            self._get_tracker(group, key_index, model).sync_telemetry(telemetry, now_mono())

    def sync_concurrency_limit(self, group: str, limit: int) -> None:
        tracker = self._trackers.get((group, None, None))
        if tracker is not None:
            tracker.concurrency_limit = limit

    async def _take_token(self, bucket: _Bucket, deadline: Monotonic) -> None:
        async with bucket.lock:
            # CRITICAL FIX: Guard inside the lock to prevent race conditions with retune()
            if bucket.rate <= 0.0:
                raise ClassifiedError(
                    ErrorClass.PROVIDER_BLOCKED,
                    f"rate_per_sec is {bucket.rate}, provider effectively disabled",
                )

            now_s = float(now_mono())
            elapsed = max(0.0, now_s - bucket.last_refill)
            bucket.tokens = min(bucket.burst, bucket.tokens + elapsed * bucket.rate)
            bucket.last_refill = now_s

            if bucket.tokens >= 1.0:
                bucket.tokens -= 1.0
                return

            deficit = 1.0 - bucket.tokens
            wait_s = deficit / bucket.rate
            available_s = as_seconds(remaining(deadline))

            if wait_s > available_s:
                raise ClassifiedError(
                    ErrorClass.RATE_LIMITED,
                    f"bucket exhausted; wait {wait_s:.2f}s > deadline {available_s:.2f}s",
                )

            bucket.tokens = 0.0
            bucket.last_refill = now_s + wait_s

        await asyncio.sleep(wait_s)

    def retune(
        self,
        provider: ProviderName,
        *,
        rate_per_sec: float | None = None,
        burst: int | None = None,
        limits: ProviderLimits | None = None,
    ) -> None:
        group = self._group_by_provider.get(provider)
        if group is None:
            raise KeyError(provider)
        bucket = self._buckets[group]
        if rate_per_sec is not None:
            bucket.rate = rate_per_sec
        if burst is not None:
            bucket.burst = float(burst)
            bucket.tokens = min(bucket.tokens, bucket.burst)
        if limits is not None:
            old_tracker = self._trackers.get((group, None, None))
            self._trackers[(group, None, None)] = _LimitTracker(
                limits=limits,
                concurrency_limit=old_tracker.concurrency_limit if old_tracker else None,
            )

    def evict_model(self, provider: ProviderName, model: ModelName) -> None:
        group = self._group_by_provider.get(provider)
        if group is None:
            return
        to_drop = [
            k
            for k in self._trackers
            if k[0] == group and k[2] == model and not (k[1] is None and k[2] is None)
        ]
        for k in to_drop:
            self._trackers.pop(k, None)

    def get_concurrency_limit(self, provider: ProviderName) -> int | None:
        group = self._group_by_provider.get(provider)
        tracker = self._trackers.get((group, None, None)) if group else None
        return tracker.concurrency_limit if tracker else None
