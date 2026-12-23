from __future__ import annotations

from contextlib import AbstractAsyncContextManager
from typing import AsyncIterator, Iterator, Mapping, Protocol, Sequence, runtime_checkable

from kernel.clock import Duration, Monotonic
from kernel.concurrency import RingBuffer
from kernel.errors import ErrorClass
from kernel.identity import ModelName, ProviderName, RouteKey, TenantId
from kernel.telemetry import UpstreamTelemetry
from kernel.types import (
    CanonicalRequest,
    CircuitStatus,
    EvalOutcome,
    NormalizedResponse,
    Outcome,
    Route,
    RouteSnapshot,
    RouteState,
    WorkloadClass,
)

__all__ = [
    "BudgetService",
    "CacheEntry",
    "CacheKey",
    "CircuitEvent",
    "CircuitRegistry",
    "KeyLease",
    "KeyVault",
    "Lease",
    "ModelDiscovery",
    "QualityAwareCache",
    "RateLimiter",
    "RegistryDelta",
    "RouteRegistry",
    "Snapshot",
    "StateBus",
    "TenantPolicy",
    "TenantRegistry",
    "TenantUsage",
]


@runtime_checkable
class CircuitRegistry(Protocol):
    def status(self, key: RouteKey) -> CircuitStatus: ...

    def is_open(self, key: RouteKey) -> bool: ...

    def record_success(self, key: RouteKey, at: Monotonic) -> None: ...

    def record_failure(
        self,
        key: RouteKey,
        err: ErrorClass,
        at: Monotonic,
        retry_after: Duration | None,
    ) -> None: ...

    def probe_attempt(self, key: RouteKey, at: Monotonic) -> bool: ...

    def force_open(self, key: RouteKey, duration: Duration, reason: str) -> None: ...

    def force_close(self, key: RouteKey) -> None: ...

    def snapshot(self) -> Mapping[RouteKey, CircuitStatus]: ...

    def subscribe(self) -> AsyncIterator[CircuitEvent]: ...


@runtime_checkable
class CircuitEvent(Protocol):
    @property
    def key(self) -> RouteKey: ...

    @property
    def status(self) -> CircuitStatus: ...

    @property
    def at(self) -> Monotonic: ...


@runtime_checkable
class KeyLease(Protocol):
    @property
    def provider(self) -> ProviderName: ...

    @property
    def api_key(self) -> str | None: ...

    @property
    def key_index(self) -> int: ...


@runtime_checkable
class KeyVault(Protocol):
    def pick(self, provider: ProviderName) -> KeyLease: ...

    def report(
        self,
        lease: KeyLease,
        error: ErrorClass | None,
        retry_after: Duration | None,
    ) -> None: ...

    def usable_count(self, provider: ProviderName) -> int: ...


@runtime_checkable
class RateLimiter(Protocol):
    async def acquire(
        self, provider: ProviderName, deadline: Monotonic, model: ModelName | None = None
    ) -> RateGrant: ...

    def record_usage(
        self, provider: ProviderName, tokens: int, model: ModelName | None = None
    ) -> None: ...

    def headroom(self, provider: ProviderName, model: ModelName | None = None) -> float: ...

    def force_rate_limited(
        self, provider: ProviderName, model: ModelName | None = None
    ) -> None: ...


@runtime_checkable
class RateGrant(Protocol):
    @property
    def provider(self) -> ProviderName: ...


@runtime_checkable
class Lease(Protocol):
    @property
    def provider(self) -> ProviderName: ...

    @property
    def api_key(self) -> str | None: ...

    @property
    def key_index(self) -> int: ...


@runtime_checkable
class BudgetService(Protocol):
    def lease(
        self,
        provider: ProviderName,
        deadline: Monotonic,
        model: ModelName | None = None,
    ) -> AbstractAsyncContextManager[Lease]: ...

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
    ) -> None: ...

    def availability(self, provider: ProviderName, model: ModelName | None = None) -> float: ...

    def has_capacity(self, provider: ProviderName, model: ModelName | None = None) -> bool: ...


@runtime_checkable
class RegistryDelta(Protocol):
    @property
    def added(self) -> tuple[Route, ...]: ...

    @property
    def removed(self) -> tuple[RouteKey, ...]: ...

    @property
    def modified(self) -> tuple[Route, ...]: ...


@runtime_checkable
class ModelDiscovery(Protocol):
    async def discover(self) -> Mapping[ProviderName, Sequence[ModelName]]: ...


@runtime_checkable
class RouteRegistry(Protocol):
    def all(self) -> Sequence[Route]: ...

    def get(self, key: RouteKey) -> Route | None: ...

    def version(self) -> int: ...

    async def refresh(self, discovery: ModelDiscovery | None = None) -> RegistryDelta: ...

    def subscribe(self) -> AsyncIterator[RegistryDelta]: ...


@runtime_checkable
class TenantPolicy(Protocol):
    @property
    def allowed_providers(self) -> frozenset[ProviderName] | None: ...

    @property
    def blocked_providers(self) -> frozenset[ProviderName]: ...

    @property
    def allowed_workloads(self) -> frozenset[WorkloadClass]: ...

    @property
    def min_iq(self) -> int: ...

    @property
    def max_cost_per_request_usd(self) -> float: ...

    @property
    def max_cost_per_day_usd(self) -> float: ...

    @property
    def rpm_limit(self) -> int | None: ...

    @property
    def tpm_limit(self) -> int | None: ...

    @property
    def require_session_id(self) -> bool: ...

    @property
    def cache_scope(self) -> str: ...

    @property
    def retention_days(self) -> int: ...

    @property
    def audit_required(self) -> bool: ...


@runtime_checkable
class TenantUsage(Protocol):
    @property
    def requests_today(self) -> int: ...

    @property
    def tokens_today(self) -> int: ...

    @property
    def cost_today_usd(self) -> float: ...


@runtime_checkable
class TenantRegistry(Protocol):
    def policy(self, tenant: TenantId) -> TenantPolicy: ...

    def record_usage(self, tenant: TenantId, cost_usd: float, tokens: int) -> None: ...

    def usage_today(self, tenant: TenantId) -> TenantUsage: ...

    def all_usage_today(self) -> Mapping[TenantId, TenantUsage]: ...


@runtime_checkable
class CacheKey(Protocol):
    @property
    def tenant(self) -> TenantId: ...

    @property
    def content_hash(self) -> bytes: ...

    @property
    def response_format_tag(self) -> str: ...

    @property
    def schema_hash(self) -> bytes | None: ...

    @property
    def sampling_signature(self) -> bytes: ...

    def to_bytes(self) -> bytes: ...


@runtime_checkable
class CacheEntry(Protocol):
    @property
    def response(self) -> NormalizedResponse: ...

    @property
    def served_route(self) -> RouteKey: ...

    @property
    def served_iq(self) -> int: ...

    @property
    def cached_at(self) -> float: ...

    @property
    def hit_count(self) -> int: ...


@runtime_checkable
class QualityAwareCache(Protocol):
    def is_cacheable(self, req: CanonicalRequest) -> bool: ...

    def eligible(self, req: CanonicalRequest, resp: NormalizedResponse) -> bool: ...

    def make_key(self, req: CanonicalRequest) -> CacheKey: ...

    async def get(self, key: CacheKey, min_iq: int = 0) -> CacheEntry | None: ...

    async def put(self, key: CacheKey, resp: NormalizedResponse, served_iq: int = 0) -> None: ...


@runtime_checkable
class Snapshot(Protocol):
    @property
    def routes(self) -> Sequence[RouteSnapshot]: ...

    @property
    def at(self) -> Monotonic: ...

    @property
    def state_version(self) -> int: ...


@runtime_checkable
class StateBus(Protocol):
    @property
    def state_version(self) -> int: ...

    @property
    def telemetry_ring(self) -> RingBuffer[Outcome]: ...

    def dashboard_routes(self) -> Iterator[tuple[Route, RouteState, CircuitStatus]]: ...

    def emit(self, outcome: Outcome) -> None: ...

    def emit_eval(self, outcome: EvalOutcome) -> None: ...

    def subscribe(self) -> AsyncIterator[Outcome]: ...

    def subscribe_eval(self) -> AsyncIterator[EvalOutcome]: ...

    def snapshot(self) -> Snapshot: ...
