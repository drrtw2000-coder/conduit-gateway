"""
BudgetService: composes KeyVault + RateLimiter + CircuitRegistry.

The serving path uses BudgetService.lease(). It returns a Lease as an
async context manager — the lease is released when the context exits,
and report() must be called exactly once inside the context.

BudgetService is the *only* place that knows the lease/release coupling.
Adapters and Brain see only Leases and Outcomes.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import AsyncIterator, Callable, Final

from kernel.clock import Duration, Monotonic, as_seconds, elapsed_since, now_mono
from kernel.concurrency import FairSemaphore
from kernel.errors import ClassifiedError, ErrorClass
from kernel.identity import ModelName, ProviderName, RouteKey
from kernel.telemetry import UpstreamTelemetry
from state.circuits import InMemoryCircuitRegistry
from state.keys import InMemoryKeyVault
from state.protocols import Lease
from state.rates import InMemoryRateLimiter

__all__ = ["BudgetService"]


log = logging.getLogger(__name__)


_MAX_KEY_RETRIES: Final[int] = 3

# Route-fatal errors justify runtime deprecation of the route itself.
# MODEL_GONE (404/410, "not a valid model ID") is definitive: the first
# occurrence quarantines the route. PROVIDER_BLOCKED may reflect
# transient account state, so it must repeat before quarantining.
_DEPRECATE_IMMEDIATE: Final[frozenset[ErrorClass]] = frozenset({ErrorClass.MODEL_GONE})
_DEPRECATE_STREAK_THRESHOLD: Final[int] = 3


_SLOTS_PER_KEY: Final[int] = 3
_PUBLIC_SLOT_BURST: Final[int] = 6


@dataclass(frozen=True, slots=True)
class _Lease:
    provider: ProviderName
    api_key: str | None
    key_index: int


class BudgetService:
    """In-process composition of key vault, rate limiter, and circuit registry."""

    def __init__(
        self,
        keys: InMemoryKeyVault,
        rates: InMemoryRateLimiter,
        circuits: InMemoryCircuitRegistry,
        *,
        slots_per_key: int = _SLOTS_PER_KEY,
        on_route_permanent_failure: Callable[[RouteKey, str], bool] | None = None,
    ) -> None:
        self._keys = keys
        self._rates = rates
        self._circuits = circuits
        self._on_route_permanent_failure = on_route_permanent_failure
        self._route_fatal_streak: dict[RouteKey, int] = {}
        self._slots_per_key = slots_per_key
        self._semaphores: dict[ProviderName, FairSemaphore] = {}
        self._concurrency_limits: dict[ProviderName, int] = {}
        self._disabled: set[ProviderName] = set()

    def register_provider(
        self,
        provider: ProviderName,
        public: bool,
        concurrency_limit: int | None = None,
    ) -> None:
        usable = self._keys.usable_count(provider)
        base_capacity = max(2, usable * self._slots_per_key) if not public else _PUBLIC_SLOT_BURST
        if concurrency_limit is not None and concurrency_limit > 0:
            capacity = min(base_capacity, concurrency_limit)
            self._concurrency_limits[provider] = concurrency_limit
        else:
            capacity = base_capacity
        self._semaphores[provider] = FairSemaphore(capacity=capacity)

    # ----- Protocol contract --------------------------------------------

    @asynccontextmanager
    async def lease(
        self,
        provider: ProviderName,
        deadline: Monotonic,
        model: ModelName | None = None,
    ) -> AsyncIterator[Lease]:
        if provider in self._disabled:
            raise ClassifiedError(ErrorClass.PROVIDER_BLOCKED, f"{provider} disabled by operator")
        sem = self._semaphores.get(provider)
        if sem is None:
            raise ClassifiedError(ErrorClass.UNKNOWN, f"unknown provider {provider}")

        last_error: ClassifiedError | None = None

        for _attempt in range(_MAX_KEY_RETRIES):
            key_lease = self._pick_key(provider, model)
            t0 = now_mono()
            grant = None
            sem_held = False
            try:
                grant = await self._rates.acquire(
                    provider,
                    deadline,
                    model,
                    key_index=key_lease.key_index,
                )
                await sem.acquire(deadline=deadline)
                sem_held = True
            except TimeoutError as exc:
                if grant is not None:
                    with suppress(Exception):
                        await grant.unwind()
                raise ClassifiedError(
                    ErrorClass.TIMEOUT,
                    f"deadline exceeded waiting for {provider} lease",
                ) from exc
            except ClassifiedError:
                if grant is not None:
                    with suppress(Exception):
                        await grant.unwind()
                raise
            except BaseException:
                if grant is not None:
                    with suppress(Exception):
                        await grant.unwind()
                raise

            # REVALIDATE: the key may have gone DEAD/COOLING during the
            # rate wait or semaphore wait. Check before yielding.
            if not self._keys.is_key_usable(provider, key_lease.key_index):
                if sem_held:
                    sem.release()
                if grant is not None:
                    with suppress(Exception):
                        await grant.unwind()
                log.warning(
                    "BudgetService %s: key %d became unusable during "
                    "lease acquisition (attempt %d/%d)",
                    provider,
                    key_lease.key_index,
                    _attempt + 1,
                    _MAX_KEY_RETRIES,
                )
                last_error = ClassifiedError(
                    ErrorClass.AUTH_EXHAUSTED,
                    f"key {key_lease.key_index} became unusable during lease",
                )
                continue  # Retry with a fresh key pick

            break  # Key is valid, proceed to yield
        else:
            # Exhausted all retries
            raise last_error or ClassifiedError(
                ErrorClass.AUTH_EXHAUSTED,
                f"no usable key after {_MAX_KEY_RETRIES} retries for {provider}",
            )

        wait_elapsed = as_seconds(elapsed_since(t0))
        if wait_elapsed > 0.05:
            log.info(
                "[lease] provider=%s waited %.3fs for capacity (rate+sem)",
                provider,
                wait_elapsed,
            )
        try:
            lease = _Lease(
                provider=provider,
                api_key=key_lease.api_key,
                key_index=key_lease.key_index,
            )
            yield lease
        finally:
            sem.release()

    def report(
        self,
        lease: Lease,
        *,
        route: RouteKey,
        succeeded: bool,
        error: ErrorClass | None,
        retry_after: Duration | None,
        telemetry: UpstreamTelemetry | None,
        prompt_tokens: int,
        completion_tokens: int,
        at: Monotonic,
        model: ModelName | None = None,
    ) -> None:
        self._keys.report(lease, None if succeeded else error, retry_after)
        if telemetry is not None and not telemetry.is_empty:
            self._rates.sync_from_telemetry(
                self._rates.get_group(lease.provider), telemetry, model, key_index=lease.key_index
            )
        if succeeded:
            self._rates.record_usage(
                lease.provider, prompt_tokens + completion_tokens, model, key_index=lease.key_index
            )
        elif error == ErrorClass.RATE_LIMITED:
            self._rates.force_rate_limited(lease.provider, model, key_index=lease.key_index)
        if succeeded:
            self._circuits.record_success(route, at)
            self._route_fatal_streak.pop(route, None)
        elif error is not None:
            if error == ErrorClass.CLIENT_DISCONNECT:
                log.info(
                    "[report] CLIENT_DISCONNECT for route=%s (recorded as circuit failure)",
                    route,
                )
            self._circuits.record_failure(route, error, at, retry_after)
            self._maybe_deprecate_route(route, error)
        self._maybe_resize_sem(lease.provider)

    def _maybe_deprecate_route(self, route: RouteKey, error: ErrorClass) -> None:
        """Quarantine routes the serving path proved permanently dead.

        Calls the ``on_route_permanent_failure`` hook (wired to
        ``RouteRegistry.deprecate_route``) when a route-fatal error class is
        reported: MODEL_GONE immediately, PROVIDER_BLOCKED after
        ``_DEPRECATE_STREAK_THRESHOLD`` consecutive failures. A success
        resets the streak. Never raises into the serving path.
        """
        if self._on_route_permanent_failure is None:
            return
        if error in _DEPRECATE_IMMEDIATE:
            streak = _DEPRECATE_STREAK_THRESHOLD
        elif error == ErrorClass.PROVIDER_BLOCKED:
            streak = self._route_fatal_streak.get(route, 0) + 1
            self._route_fatal_streak[route] = streak
        else:
            self._route_fatal_streak.pop(route, None)
            return
        if streak < _DEPRECATE_STREAK_THRESHOLD:
            return
        try:
            newly = self._on_route_permanent_failure(route, f"upstream reported {error.value}")
        except Exception:
            log.exception("Runtime deprecation callback failed for route=%s", route)
            return
        self._route_fatal_streak.pop(route, None)
        if newly:
            log.warning(
                "[report] route=%s quarantined (runtime deprecation, error=%s)",
                route,
                error.value,
            )

    def availability(self, provider: ProviderName, model: ModelName | None = None) -> float:
        if provider in self._disabled:
            return 0.0
        usable = self._keys.usable_count(provider)
        sem = self._semaphores.get(provider)
        if sem is None:
            return 0.0
        usable_ratio = (
            1.0
            if self._is_public(provider)
            else (usable / max(1, sem.capacity / self._slots_per_key))
        )
        slot_pressure = (sem.capacity - sem.available) / max(1, sem.capacity)
        rate_headroom = self._rates.headroom(provider, model)
        return max(0.0, min(usable_ratio, rate_headroom) * (1.0 - slot_pressure * 0.5))

    def has_capacity(self, provider: ProviderName, model: ModelName | None = None) -> bool:
        if provider in self._disabled:
            return False
        if self._keys.usable_count(provider) == 0 and not self._is_public(provider):
            return False
        return self._rates.headroom(provider, model) > 0.0

    def set_enabled(self, provider: ProviderName, enabled: bool) -> None:
        if enabled:
            self._disabled.discard(provider)
        else:
            self._disabled.add(provider)

    def snapshot(self) -> dict[ProviderName, dict[str, object]]:
        out: dict[ProviderName, dict[str, object]] = {}
        for prov, sem in self._semaphores.items():
            out[prov] = {
                "enabled": prov not in self._disabled,
                "sem_capacity": sem.capacity,
                "sem_available": sem.available,
                "headroom": self._rates.headroom(prov),
                "keys": self._keys.snapshot().get(prov, []),
            }
        return out

    # ----- Internals -----------------------------------------------------

    def _pick_key(self, provider: ProviderName, model: ModelName | None) -> Lease:
        if self._rates.get_scope(provider) != "per_key":
            return self._keys.pick(provider)
        indices = self._keys.usable_indices(provider)
        if len(indices) <= 1:
            return self._keys.pick(provider)
        # indices are cursor-rotated; max() picks highest headroom, ties => round-robin.
        best = max(indices, key=lambda i: self._rates.headroom(provider, model, i))
        return self._keys.lease_index(provider, best)

    def _is_public(self, provider: ProviderName) -> bool:
        return not self._keys.snapshot().get(provider)

    def _maybe_resize_sem(self, provider: ProviderName) -> None:
        if self._is_public(provider):
            return
        if provider in self._concurrency_limits:
            return
        usable = self._keys.usable_count(provider)
        sem = self._semaphores.get(provider)
        if sem is None:
            return
        target = max(2, usable * self._slots_per_key)
        if target != sem.capacity:
            sem.resize(target)
            log.debug("BudgetService %s: sem resized to %d", provider, target)
