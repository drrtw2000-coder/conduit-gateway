"""
Singleflight request coalescing.

Deduplicates identical in-flight requests so that only one upstream call is
made and all concurrent waiters share the result. The coalescing key is the
cache key, so it aligns with cache semantics: two requests that would hit the
same cache entry should also share the same upstream execution.

Thread-safety: designed for single-threaded asyncio (the serving loop).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable, TypeVar

log = logging.getLogger(__name__)

T = TypeVar("T")


class SingleFlight:
    """
    Ensures that only one execution is in-flight for a given key.

    Subsequent callers with the same key await the first execution and share
    its result (or its exception). The in-flight entry is removed in `finally`
    so later requests execute fresh.
    """

    def __init__(self) -> None:
        self._in_flight: dict[bytes, asyncio.Future[Any]] = {}
        self._stats = {"hits": 0, "misses": 0, "errors": 0}

    async def do(self, key: bytes, fn: Callable[[], Awaitable[T]]) -> T:
        """
        Execute fn() for the given key, deduplicating concurrent calls.

        If another call with the same key is already in-flight, await its
        future instead of executing fn() again.

        Cancellation discipline: EVERY future created here is resolved on
        every exit path. ``CancelledError`` is a ``BaseException`` in
        Python 3.8+, so the leader's cancellation must be forwarded to
        waiters via ``fut.cancel()`` — catching only ``Exception`` would
        leave coalesced waiters hanging until their own deadline.

        Single-threaded asyncio invariant: the check-then-insert below
        contains no ``await``, so it is atomic on the event loop. Do not
        add an ``await`` between the membership check and the insert.
        """
        if key in self._in_flight:
            self._stats["hits"] += 1
            return await self._in_flight[key]

        self._stats["misses"] += 1
        fut: asyncio.Future[T] = asyncio.get_running_loop().create_future()
        self._in_flight[key] = fut

        try:
            result = await fn()
            fut.set_result(result)
            return result
        except BaseException as exc:
            self._stats["errors"] += 1
            if isinstance(exc, asyncio.CancelledError):
                # Forward cancellation: waiters must see themselves as
                # cancelled, not receive a plain exception.
                fut.cancel()
            else:
                # Includes KeyboardInterrupt/SystemExit — the leader is
                # dying; waiters must not hang on an unresolved future.
                fut.set_exception(exc)
            raise
        finally:
            self._in_flight.pop(key, None)

    def stats(self) -> dict[str, int]:
        return dict(self._stats)
