"""
Per-loop httpx client.

httpx connection-pool primitives (locks/events) bind to the event loop that
first uses them. This gateway shares a single HTTP client between the serving
loop and BackgroundLoop's dedicated thread loop, which previously surfaced as
``<asyncio.locks.Event> is bound to a different event loop`` at request time
(seen on Groq/openai_compat serving calls that followed background discovery).

``LoopScopedHTTPClient`` lazily creates one real ``httpx.AsyncClient`` per
event loop and delegates verb calls to it, so each loop only ever touches its
own client instance.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx

__all__ = ["HTTPClient", "LoopScopedHTTPClient", "PerHostTransport"]

log = logging.getLogger(__name__)


class PerHostTransport(httpx.AsyncBaseTransport):
    """
    Wraps httpx.AsyncHTTPTransport to provide isolated connection pools per hostname.
    Prevents connection pool starvation when proxying to multiple LLM providers.
    """

    def __init__(self, limits: httpx.Limits) -> None:
        self._limits = limits
        self._transports: dict[str, httpx.AsyncHTTPTransport] = {}
        self._lock = asyncio.Lock()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host not in self._transports:
            async with self._lock:
                # Double-checked locking to prevent race conditions and transport leaks
                if host not in self._transports:
                    self._transports[host] = httpx.AsyncHTTPTransport(
                        limits=self._limits,
                        http2=True,  # Must be set here, as AsyncClient won't pass it to custom transports
                    )
        return await self._transports[host].handle_async_request(request)

    async def aclose(self) -> None:
        async with self._lock:
            transports = list(self._transports.values())
            self._transports.clear()

        # Close outside the lock to avoid holding the lock during network I/O
        for transport in transports:
            await transport.aclose()


class HTTPClient:
    """Structural type for the subset of httpx.AsyncClient used in the gateway."""

    async def post(self, *args: Any, **kwargs: Any) -> Any: ...
    async def get(self, *args: Any, **kwargs: Any) -> Any: ...
    async def head(self, *args: Any, **kwargs: Any) -> Any: ...
    def stream(self, *args: Any, **kwargs: Any) -> Any: ...
    async def aclose(self) -> None: ...


class LoopScopedHTTPClient:
    """
    Hands each event loop its own httpx.AsyncClient.

    httpx internals bind to the loop that first drives them. Sharing one client
    across the serving loop and BackgroundLoop's thread loop raises
    "bound to a different event loop". We instead keep a client per loop,
    creating it lazily on first use within that loop.
    """

    def __init__(self, *, timeout: httpx.Timeout, limits: httpx.Limits) -> None:
        self._timeout = timeout
        self._limits = limits
        # id(loop) -> AsyncClient. The owning loop object is tracked separately
        # (``_owner_loops``) so entries can be validated by identity: CPython may
        # reuse a dead loop's id() for a new loop object, and returning a client
        # whose primitives are bound to a closed loop is exactly the failure this
        # class exists to prevent.
        self._clients: dict[int, httpx.AsyncClient] = {}
        self._owner_loops: dict[int, asyncio.AbstractEventLoop] = {}

    def _current_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        key = id(loop)
        client = self._clients.get(key)
        if client is not None and self._owner_loops.get(key) is loop:
            return client
        # Stale entry: id() reused after the old loop was garbage-collected.
        # Discard it so the current loop gets a fresh, correctly-bound client.
        self._clients.pop(key, None)
        self._owner_loops.pop(key, None)
        transport = PerHostTransport(self._limits)
        client = httpx.AsyncClient(timeout=self._timeout, transport=transport)
        self._clients[key] = client
        self._owner_loops[key] = loop
        return client

    async def aclose(self) -> None:
        clients = list(self._clients.values())
        self._clients.clear()
        self._owner_loops.clear()
        for client in clients:
            try:
                await client.aclose()
            except Exception:
                log.debug("Error closing loop-scoped http client", exc_info=True)

    async def post(self, *args: Any, **kwargs: Any) -> Any:
        return await self._current_client().post(*args, **kwargs)

    async def get(self, *args: Any, **kwargs: Any) -> Any:
        return await self._current_client().get(*args, **kwargs)

    async def head(self, *args: Any, **kwargs: Any) -> Any:
        return await self._current_client().head(*args, **kwargs)

    def stream(self, *args: Any, **kwargs: Any) -> Any:
        return self._current_client().stream(*args, **kwargs)
