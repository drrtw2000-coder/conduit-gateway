"""Tests for ops/http_client.py — per-loop httpx client isolation.

The whole point of LoopScopedHTTPClient is that each asyncio event loop gets
its own httpx.AsyncClient (sharing one across loops raised
"bound to a different event loop"). These tests pin that invariant and the
per-host transport pooling in PerHostTransport."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from ops.http_client import LoopScopedHTTPClient, PerHostTransport


class _FakeAsyncClient:
    """Records calls; stands in for httpx.AsyncClient in isolation tests."""

    def __init__(self, *args, **kwargs) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []
        self.closed = False

    async def post(self, *args, **kwargs) -> str:
        self.calls.append(("post", args, kwargs))
        return "posted"

    async def get(self, *args, **kwargs) -> str:
        self.calls.append(("get", args, kwargs))
        return "got"

    async def aclose(self) -> None:
        self.closed = True


async def _make_client_on_loop(limits, results: list, loops: list | None = None) -> None:
    client = LoopScopedHTTPClient(timeout=httpx.Timeout(5.0), limits=limits)
    await client.get("https://example.test/x")  # force client on THIS loop
    results.append(client)
    if loops is not None:
        # Keep the loop object alive so its id is not recycled between the
        # two asyncio.run() calls (which would make the loop-id keys collide).
        loops.append(asyncio.get_running_loop())


def test_isolation_across_event_loops(monkeypatch: pytest.MonkeyPatch) -> None:
    """Different event loops must produce different underlying clients."""
    monkeypatch.setattr("ops.http_client.httpx.AsyncClient", lambda *a, **k: _FakeAsyncClient())
    limits = httpx.Limits(max_connections=1)

    results: list[LoopScopedHTTPClient] = []
    loops: list = []
    asyncio.run(_make_client_on_loop(limits, results, loops))
    asyncio.run(_make_client_on_loop(limits, results, loops))

    assert len(results) == 2
    c1, c2 = results
    assert c1._clients and c2._clients
    assert set(c1._clients.keys()) != set(c2._clients.keys())


async def test_same_loop_reuses_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ops.http_client.httpx.AsyncClient", lambda *a, **k: _FakeAsyncClient())
    limits = httpx.Limits(max_connections=1)
    client = LoopScopedHTTPClient(timeout=httpx.Timeout(5.0), limits=limits)

    await client.post("https://a.test/1")
    await client.get("https://a.test/2")
    assert len(client._clients) == 1
    underlying = next(iter(client._clients.values()))
    assert len(underlying.calls) == 2


async def test_stale_loop_entry_is_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate the id() reuse hazard and pin the recovery path.

    CPython may recycle a dead loop's id() for a new loop object. If the old
    client were returned, its primitives would be bound to a closed loop.
    Corrupting the owner record should trigger a fresh client, not reuse."""
    monkeypatch.setattr("ops.http_client.httpx.AsyncClient", lambda *a, **k: _FakeAsyncClient())
    limits = httpx.Limits(max_connections=1)
    client = LoopScopedHTTPClient(timeout=httpx.Timeout(5.0), limits=limits)

    await client.post("https://a.test/1")
    loop = asyncio.get_running_loop()
    key = id(loop)
    original = client._clients[key]
    assert client._owner_loops[key] is loop

    # Simulate id() reuse: the cached key now claims a *different* loop owns
    # this client. The stale entry must be discarded, not served.
    client._owner_loops[key] = object()

    await client.get("https://b.test/2")
    assert client._clients[key] is not original
    assert client._owner_loops[key] is loop
    assert len(client._clients) == 1


async def test_aclose_clears_and_closes_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ops.http_client.httpx.AsyncClient", lambda *a, **k: _FakeAsyncClient())
    limits = httpx.Limits(max_connections=1)
    client = LoopScopedHTTPClient(timeout=httpx.Timeout(5.0), limits=limits)
    await client.post("https://a.test/1")

    underlying = next(iter(client._clients.values()))
    await client.aclose()

    assert underlying.closed is True
    assert client._clients == {}


class _RecordingTransport(httpx.AsyncBaseTransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"ok")


def test_per_host_transport_pools_by_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """One pooled transport per distinct host; same host reuses."""
    monkeypatch.setattr(
        "ops.http_client.httpx.AsyncHTTPTransport",
        lambda **kwargs: _RecordingTransport(),
    )
    limits = httpx.Limits(max_connections=2)
    transport = PerHostTransport(limits)

    async def _run() -> None:
        await transport.handle_async_request(httpx.Request("GET", "https://a.test/x"))
        await transport.handle_async_request(httpx.Request("GET", "https://a.test/y"))
        assert len(transport._transports) == 1  # same host -> reuse
        await transport.handle_async_request(httpx.Request("GET", "https://b.test/z"))
        assert len(transport._transports) == 2  # new host -> new pool

    asyncio.run(_run())


def test_per_host_transport_aclose_closes_all(monkeypatch: pytest.MonkeyPatch) -> None:
    closed = []

    class _ClosingTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=b"ok")

        async def aclose(self) -> None:
            closed.append(1)

    monkeypatch.setattr(
        "ops.http_client.httpx.AsyncHTTPTransport",
        lambda **kwargs: _ClosingTransport(),
    )
    transport = PerHostTransport(httpx.Limits(max_connections=2))

    async def _run() -> None:
        await transport.handle_async_request(httpx.Request("GET", "https://a.test/x"))
        await transport.handle_async_request(httpx.Request("GET", "https://b.test/y"))
        await transport.aclose()

    asyncio.run(_run())
    assert len(closed) == 2
