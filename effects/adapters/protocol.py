"""Provider adapter contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import AsyncIterator, Protocol, runtime_checkable

from kernel.clock import Monotonic
from kernel.errors import ClassifiedError
from kernel.identity import ModelName
from kernel.telemetry import TelemetryProfile
from kernel.types import (
    CanonicalRequest,
    Capability,
    NormalizedChunk,
    Route,
)

__all__ = [
    "CacheDirectives",
    "Credentials",
    "ProviderAdapter",
    "ProviderRequest",
]


@dataclass(frozen=True, slots=True)
class Credentials:
    """Opaque credential bundle. Adapters interpret the api_key field."""

    api_key: str | None
    key_index: int


@dataclass(frozen=True, slots=True)
class CacheDirectives:
    """Prompt-cache directives a route+request can express."""

    cacheable_prefix_hash: bytes
    breakpoint_count: int


@dataclass(frozen=True, slots=True)
class ProviderRequest:
    """The canonical request lowered for a specific Route."""

    canonical: CanonicalRequest
    route: Route
    deadline: Monotonic
    stream: bool
    telemetry_profile: TelemetryProfile = TelemetryProfile.NONE
    rate_limit_group: str | None = None


@runtime_checkable
class ProviderAdapter(Protocol):
    """The single contract every adapter implements."""

    name: str

    async def call(
        self,
        request: ProviderRequest,
        credentials: Credentials,
    ) -> AsyncIterator[NormalizedChunk]:
        """Make the upstream call and yield normalized chunks."""
        ...

    def count_tokens(self, request: CanonicalRequest, route: Route) -> int:
        """Estimate input tokens for routing decisions."""
        ...

    def classify_error(self, exc: BaseException) -> ClassifiedError:
        """Map any exception to a ClassifiedError."""
        ...

    def capabilities_for(self, model: ModelName) -> Capability:
        """Return adapter-curated capabilities for a model name."""
        ...

    def cache_directives(self, request: ProviderRequest) -> CacheDirectives | None:
        """Optional prompt-cache directives."""
        ...
