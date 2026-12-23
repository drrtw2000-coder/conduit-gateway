"""
Result types for the canonical serving lifecycle.

A Result captures everything orchestration learned about a served
request: the final response, the chain of attempts, timing, cost.

The frontend translators turn Result back into wire format. The
StateBus consumes Result indirectly via the Outcome derived from it.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import AsyncIterator, Literal

from kernel.clock import Monotonic, WallTime, as_seconds, remaining
from kernel.errors import ClassifiedError, ErrorClass
from kernel.identity import RequestId, RouteKey, TenantId
from kernel.types import (
    NormalizedChunk,
    NormalizedResponse,
    WorkloadClass,
)

__all__ = [
    "AttemptRole",
    "Finalizer",
    "Result",
    "ServedAttempt",
    "StreamingResult",
]


AttemptRole = Literal["solo", "primary", "hedge", "cascade", "degraded"]


@dataclass(frozen=True, slots=True)
class ServedAttempt:
    """
    A single attempt's record.

    The executor produces one of these per try (whether it won, lost a
    hedge race, or failed). Multiple attempts roll up into a Result.
    """

    route: RouteKey
    role: AttemptRole
    started_at: Monotonic
    finished_at: Monotonic
    succeeded: bool
    error: ErrorClass | None
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float

    @property
    def latency_s(self) -> float:
        return float(self.finished_at) - float(self.started_at)


@dataclass(frozen=True, slots=True)
class Result:
    """
    A served, materialized response.

    Returned by orchestration.serve() for non-streaming requests, and
    by orchestration.serve_stream() after the stream has finalized.
    """

    request_id: RequestId
    tenant: TenantId
    workload: WorkloadClass
    response: NormalizedResponse
    attempts: tuple[ServedAttempt, ...]
    cache_hit: bool
    served_at: WallTime
    total_latency_s: float

    @property
    def succeeded(self) -> bool:
        return self.response.content is not None


@dataclass(frozen=True, slots=True)
class StreamingResult:
    """
    Container for a streaming response.

    The chunks AsyncIterator is consumed by the frontend translator.
    finalize() returns a Result describing what was served after
    the stream completes — used for cache fill and outcome emission.
    """

    request_id: RequestId
    tenant: TenantId
    workload: WorkloadClass
    chunks: AsyncIterator[NormalizedChunk]
    finalize: "Finalizer"


class Finalizer:
    """
    Set by the executor when the stream is exhausted or cancelled.

    The frontend translator calls finalize.get() after iterating chunks
    to obtain the final Result and emit telemetry.
    """

    def __init__(self, deadline: Monotonic | None = None) -> None:
        self._fut: asyncio.Future[Result] = asyncio.get_running_loop().create_future()
        self._deadline = deadline

    def set(self, result: Result) -> None:
        if not self._fut.done():
            self._fut.set_result(result)

    def set_error(self, exc: BaseException) -> None:
        if not self._fut.done():
            self._fut.set_exception(exc)

    async def get(self) -> Result:
        if self._deadline is not None:
            timeout = max(0.1, as_seconds(remaining(self._deadline)))
            try:
                # ARCHITECTURAL FIX: Bound the wait by the remaining request deadline
                return await asyncio.wait_for(self._fut, timeout=timeout)
            except asyncio.TimeoutError as exc:
                if not self._fut.done():
                    self._fut.cancel()
                raise ClassifiedError(ErrorClass.TIMEOUT, "stream finalization timed out") from exc
        return await self._fut
