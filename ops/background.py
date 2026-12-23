"""
Background loop: runs background workloads on a dedicated thread.

Two categories of background tasks:

1. Loop-local tasks (dashboard broadcaster, model discovery sync):
   Run entirely on the background loop. No bridge needed — they never touch
   the serving loop.

2. Serving-loop tasks (eval loop, shadow mirror, capability restorer, judge):
   Call ``lifecycle.serve()``, which needs the serving loop's ``FairSemaphore``
   and budget lease path. These tasks marshal their ``lifecycle.serve()``
   calls back to the serving loop via ``run_on_serving_loop()`` (the
   loop-bridge). The orchestration logic runs on the background loop; the
   actual upstream HTTP calls execute on the serving loop.

The ``BackgroundLoop`` owns a daemon thread with its own event loop.
``submit()`` schedules coroutines on the background loop. A ``serving_loop``
reference is captured at ``start()`` for the loop-bridge.

This preserves the single-loop invariant for the serving path: every
``FairSemaphore.acquire``/``BudgetService.lease`` happens on the serving loop,
so no cross-thread synchronization of asyncio primitives is required.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Awaitable, Protocol, TypeVar

__all__ = ["BackgroundLoop", "TaskSpawner"]
log = logging.getLogger(__name__)
T = TypeVar("T")


class TaskSpawner(Protocol):
    def submit(self, coro: Awaitable[object], *, name: str) -> None: ...


class BackgroundLoop:
    """
    Runs background tasks on a dedicated thread with its own event loop.
    The serving loop never blocks on background work.

    Thread-safety contract:
    - ``submit()`` is callable from any thread (uses ``run_coroutine_threadsafe``).
    - Background tasks may read State via ``bus.snapshot()`` (returns frozen data).
    - Background tasks that call ``lifecycle.serve()`` MUST use the loop-bridge
      (``run_on_serving_loop``) so the call executes on the serving loop.
    - Background tasks must NOT hold references to mutable State internals.
    """

    def __init__(self) -> None:
        self._tasks: set[asyncio.Task[object]] = set()
        self._running = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._serving_loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._started = threading.Event()

    @property
    def serving_loop(self) -> asyncio.AbstractEventLoop | None:
        """The serving loop reference, for loop-bridge calls."""
        return self._serving_loop

    def submit(self, coro: Awaitable[T], *, name: str) -> None:
        """Schedule a coroutine on the background loop. Thread-safe."""
        if not self._running or self._loop is None:
            if hasattr(coro, "close"):
                coro.close()
            raise RuntimeError("BackgroundLoop not started")

        async def _runner() -> None:
            try:
                await coro
            except asyncio.CancelledError:
                pass
            except Exception:
                log.exception("Background task failed: %s", name)

        # Schedule on the background loop, NOT the serving loop.
        asyncio.run_coroutine_threadsafe(_runner(), self._loop)
        log.debug("Background task submitted: %s", name)

    async def start(self) -> None:
        """Start the background thread. Must be called from the serving loop."""
        if self._running:
            return
        self._running = True
        self._serving_loop = asyncio.get_running_loop()

        def _thread_main() -> None:
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._started.set()
            try:
                self._loop.run_forever()
            finally:
                self._loop.close()

        self._thread = threading.Thread(
            target=_thread_main,
            name="conduit-background",
            daemon=True,
        )
        self._thread.start()
        self._started.wait(timeout=5.0)
        if not self._started.is_set():
            self._running = False
            raise RuntimeError("BackgroundLoop thread failed to start")
        log.info("Background loop started (dedicated thread)")

    async def stop(self) -> None:
        """Stop the background thread. Must be called from the serving loop."""
        if not self._running:
            return
        self._running = False

        if self._loop is not None and self._loop.is_running():
            # Cancel all pending tasks on the background loop.
            async def _cancel_all() -> None:
                tasks = [
                    t
                    for t in asyncio.all_tasks(self._loop)
                    if t is not asyncio.current_task(self._loop)
                ]
                for task in tasks:
                    task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)

            future = asyncio.run_coroutine_threadsafe(_cancel_all(), self._loop)
            try:
                future.result(timeout=10.0)
            except Exception:
                log.exception("Error cancelling background tasks")

            self._loop.call_soon_threadsafe(self._loop.stop)

        if self._thread is not None:
            self._thread.join(timeout=10.0)
            self._thread = None

        self._loop = None
        self._serving_loop = None
        log.info("Background loop stopped")

    def run_on_serving_loop(self, coro: Awaitable[T]) -> Awaitable[T]:
        """
        Loop-bridge: marshal a coroutine to the serving loop.

        Use this for ``lifecycle.serve()`` calls from background tasks so the
        budget lease / ``FairSemaphore`` acquisition runs on the serving loop
        (where those asyncio primitives live). Returns an awaitable that
        resolves with the serving loop's result.
        """
        if self._serving_loop is None:
            raise RuntimeError("BackgroundLoop not started")
        future = asyncio.run_coroutine_threadsafe(coro, self._serving_loop)
        return asyncio.wrap_future(future)
