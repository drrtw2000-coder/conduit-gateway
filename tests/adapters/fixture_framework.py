"""Fixture-based adapter testing."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

import httpx

from effects.adapters.protocol import Credentials, ProviderAdapter, ProviderRequest
from kernel.types import NormalizedChunk

__all__ = [
    "FIXTURE_DIR",
    "RecordedExchange",
    "collect_chunks",
    "load_fixture",
    "make_http_client",
]

FIXTURE_DIR = Path(__file__).parent / "fixtures"


@dataclass
class RecordedExchange:
    request_method: str
    request_url: str
    request_headers: dict[str, str]
    request_body: dict[str, Any] | None
    response_status: int
    response_headers: dict[str, str]
    response_body_lines: list[str] = field(default_factory=list)
    response_body_json: dict[str, Any] | None = None


class FixtureTransport(httpx.AsyncBaseTransport):
    """Replays a fixture against any httpx call."""

    def __init__(self, fixture: RecordedExchange) -> None:
        self._fixture = fixture

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        fixture = self._fixture
        if fixture.response_body_json is not None:
            return httpx.Response(
                status_code=fixture.response_status,
                headers=fixture.response_headers,
                content=json.dumps(fixture.response_body_json).encode(),
                request=request,
            )

        class AsyncIteratorByteStream(httpx.AsyncByteStream):
            def __init__(self, iterator: AsyncIterator[bytes]) -> None:
                self._iterator = iterator

            async def __aiter__(self) -> AsyncIterator[bytes]:
                async for chunk in self._iterator:
                    yield chunk

        async def gen() -> AsyncIterator[bytes]:
            for line in fixture.response_body_lines:
                yield (line + "\n").encode()

        return httpx.Response(
            status_code=fixture.response_status,
            headers=fixture.response_headers,
            stream=AsyncIteratorByteStream(gen()),
            request=request,
        )


def load_fixture(name: str) -> RecordedExchange:
    path = FIXTURE_DIR / f"{name}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    return RecordedExchange(**raw)


async def collect_chunks(
    adapter: ProviderAdapter,
    request: ProviderRequest,
    credentials: Credentials,
) -> list[NormalizedChunk]:
    chunks: list[NormalizedChunk] = []
    async for chunk in adapter.call(request, credentials):
        chunks.append(chunk)
    return chunks


def make_http_client(fixture: RecordedExchange) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=FixtureTransport(fixture))
