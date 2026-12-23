"""
Fake adapter for integration testing.

Lets tests prescribe per-route, per-call behavior:
- chunks to emit (for streams)
- response to return (for sync)
- error to raise
- delay before responding
- delay between chunks (for stream timing tests)
"""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import AsyncIterator

from effects.adapters.protocol import Credentials, ProviderRequest
from kernel.errors import ClassifiedError, ErrorClass
from kernel.identity import ModelName, RouteKey
from kernel.types import (
    Capability,
    NormalizedChunk,
)


@dataclass
class _Script:
    chunks: list[NormalizedChunk] = field(default_factory=list)
    chunk_delay_s: float = 0.0
    initial_delay_s: float = 0.0
    error: ClassifiedError | None = None


class FakeAdapter:
    name = "fake"

    def __init__(self):
        self._scripts: dict[RouteKey, deque[_Script]] = defaultdict(deque)
        self._calls: list[tuple[RouteKey, bool]] = []

    def script(self, route: RouteKey, script: _Script) -> None:
        self._scripts[route].append(script)

    def calls_for(self, route: RouteKey) -> int:
        return sum(1 for r, _ in self._calls if r == route)

    async def call(
        self, request: ProviderRequest, credentials: Credentials
    ) -> AsyncIterator[NormalizedChunk]:
        route_key = request.route.key
        self._calls.append((route_key, request.stream))
        scripts = self._scripts[route_key]
        if not scripts:
            raise ClassifiedError(ErrorClass.UNKNOWN, "no script")
        script = scripts.popleft()
        if script.initial_delay_s > 0:
            await asyncio.sleep(script.initial_delay_s)
        if script.error is not None:
            raise script.error
        for c in script.chunks:
            if script.chunk_delay_s > 0:
                await asyncio.sleep(script.chunk_delay_s)
            yield c

    def count_tokens(self, request, route) -> int:
        return 100  # arbitrary

    def classify_error(self, exc) -> ClassifiedError:
        if isinstance(exc, ClassifiedError):
            return exc
        return ClassifiedError(ErrorClass.UNKNOWN, str(exc))

    def capabilities_for(self, model: ModelName) -> Capability:
        return Capability.CHAT | Capability.STREAMING

    def cache_directives(self, request) -> None:
        return None
