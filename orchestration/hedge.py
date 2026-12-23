"""
Hedge race primitives.

``race_hedge()`` and ``race_stream_first_chunk()`` implement the two
hedging strategies used by the executor:

- **Sync hedge** (non-streaming): launch primary; if it doesn't return
  within the TTFT budget OR it fast-fails, launch hedge in parallel.
  Return whichever finishes first, preferring primary on a tie.
- **Stream hedge** (streaming): same as above but the race condition is
  the arrival of the FIRST CHUNK from each upstream, not the final
  response. The winning iterator is returned to the caller; the losing
  iterator is cancelled.

Cancellation discipline
-----------------------
Every exit path is responsible for cancelling the loser. We use
``asyncio.wait_for(asyncio.shield(task), ...)`` to set a soft deadline
without cancelling the task -- the task continues running in the
background and is reaped explicitly via ``_cancel_and_reap`` once the
winner is determined. The ``_BufferedAsyncIterator.aclose()`` propagates
to the inner ``stream_mux.wrap`` generator so its ``finally`` block
(budget report) always runs, even if the loser is dropped without
being drained.

The race uses ``TaskGroup`` for structured concurrency. No bare
``asyncio.create_task``. All cancellations propagate cleanly through
the ``__aexit__`` chain.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, AsyncIterator, Awaitable, Callable, TypeVar

from kernel.clock import Duration, Monotonic, as_seconds, now_mono, remaining
from kernel.concurrency import TaskGroup
from kernel.errors import ClassifiedError, ErrorClass
from kernel.identity import RouteKey
from kernel.types import NormalizedChunk
from orchestration.stream_mux import StreamMultiplexer

__all__ = [
    "HedgeOutcome",
    "open_stream_with_first_chunk",
    "race_hedge",
    "race_stream_first_chunk",
]


T = TypeVar("T")
StreamOpenResult = tuple[AsyncIterator[NormalizedChunk], StreamMultiplexer, Monotonic]
StreamRaceResult = tuple[
    AsyncIterator[NormalizedChunk],
    StreamMultiplexer,
    RouteKey,
    Monotonic,
    bool,
]

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sync hedge
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class HedgeOutcome:
    primary_kind: str  # "ok" | "fail"
    primary_result: Any
    primary_started_at: Monotonic
    hedge_launched: bool
    hedge_kind: str | None  # "ok" | "fail" | None
    hedge_result: Any | None
    hedge_started_at: Monotonic | None


async def race_hedge(
    *,
    primary_call: Callable[[], Awaitable],
    hedge_call: Callable[[], Awaitable],
    ttft_budget: Duration,
    deadline: Monotonic,
) -> HedgeOutcome:
    """
    Run primary; if it doesn't produce a result by ``ttft_budget``, or if
    it fast-fails before the budget elapses, launch hedge in parallel.
    Return whichever finishes first, preferring primary on a tie.

    The loser is explicitly cancelled. If both fail, the primary's
    failure is returned (it had the head start). The hedge is only
    skipped when primary wins outright.
    """
    primary_started = now_mono()

    async def _primary():
        return await primary_call()

    async def _hedge():
        return await hedge_call()

    async with TaskGroup(cancel_on_error=False, raise_first=False) as tg:
        primary_task = tg.spawn(_primary(), name="hedge-primary")
        primary_done_result: tuple[str, Any, Monotonic] | None = None
        try:
            primary_done = await asyncio.wait_for(
                asyncio.shield(primary_task),
                timeout=as_seconds(ttft_budget),
            )
        except asyncio.TimeoutError:
            # Primary is still running past TTFT. We will not wait for
            # it here; launch hedge in parallel and let the loser
            # be reaped at the end of this function.
            pass
        except asyncio.CancelledError:
            raise
        except ClassifiedError as exc:
            primary_done_result = ("fail", exc, primary_started)
        except Exception as exc:
            primary_done_result = (
                "fail",
                ClassifiedError(ErrorClass.UNKNOWN, str(exc)),
                primary_started,
            )
        else:
            kind, result, started = primary_done
            if kind == "ok":
                return HedgeOutcome(
                    primary_kind=kind,
                    primary_result=result,
                    primary_started_at=started,
                    hedge_launched=False,
                    hedge_kind=None,
                    hedge_result=None,
                    hedge_started_at=None,
                )
            primary_done_result = (kind, result, started)

        # Either we timed out waiting for primary, or primary failed
        # before TTFT. Launch hedge and race them.
        hedge_started = now_mono()
        hedge_task = tg.spawn(_hedge(), name="hedge-secondary")
        tasks = [primary_task, hedge_task]
        done, _ = await asyncio.wait(
            tasks,
            return_when=asyncio.FIRST_COMPLETED,
            timeout=max(0.0, as_seconds(remaining(deadline))),
        )
        if not done:
            await _cancel_and_reap(tasks)
            raise ClassifiedError(ErrorClass.TIMEOUT, "hedge race deadline")

        # Primary finished first.
        if primary_task in done:
            primary_done_result = _result_of(primary_task, primary_started)
            kind, result, _ = primary_done_result
            if kind == "ok":
                await _cancel_and_reap([hedge_task])
                return HedgeOutcome(
                    primary_kind=kind,
                    primary_result=result,
                    primary_started_at=primary_started,
                    hedge_launched=True,
                    hedge_kind=None,
                    hedge_result=None,
                    hedge_started_at=hedge_started,
                )

        # Hedge finished first.
        if hedge_task in done:
            h_kind, h_result, _ = _result_of(hedge_task, hedge_started)
            if h_kind == "ok":
                await _cancel_and_reap([primary_task])
                primary_kind = "fail" if primary_done_result is None else primary_done_result[0]
                primary_result: Any = (
                    ClassifiedError(ErrorClass.TIMEOUT, "primary slower than hedge")
                    if primary_done_result is None
                    else primary_done_result[1]
                )
                return HedgeOutcome(
                    primary_kind=primary_kind,
                    primary_result=primary_result,
                    primary_started_at=primary_started,
                    hedge_launched=True,
                    hedge_kind="ok",
                    hedge_result=h_result,
                    hedge_started_at=hedge_started,
                )
            if primary_done_result is not None:
                return HedgeOutcome(
                    primary_kind=primary_done_result[0],
                    primary_result=primary_done_result[1],
                    primary_started_at=primary_done_result[2],
                    hedge_launched=True,
                    hedge_kind="fail",
                    hedge_result=h_result,
                    hedge_started_at=hedge_started,
                )
            # Hedge failed; primary still running. Wait for primary.
            try:
                primary_task_result = await asyncio.wait_for(
                    asyncio.shield(primary_task),
                    timeout=max(0.0, as_seconds(remaining(deadline))),
                )
            except asyncio.TimeoutError:
                await _cancel_and_reap([primary_task])
                return HedgeOutcome(
                    primary_kind="fail",
                    primary_result=ClassifiedError(ErrorClass.TIMEOUT, "deadline after hedge fail"),
                    primary_started_at=primary_started,
                    hedge_launched=True,
                    hedge_kind="fail",
                    hedge_result=h_result,
                    hedge_started_at=hedge_started,
                )
            kind, result, started = primary_task_result
            return HedgeOutcome(
                primary_kind=kind,
                primary_result=result,
                primary_started_at=started,
                hedge_launched=True,
                hedge_kind="fail",
                hedge_result=h_result,
                hedge_started_at=hedge_started,
            )

        # Primary finished (failure recorded) and hedge still pending --
        # race the hedge against the remaining deadline. The control flow
        # above guarantees we reach this point with primary done (the
        # primary-task-in-done branch returns) and hedge not in done.
        if primary_done_result is not None:
            try:
                await asyncio.wait_for(
                    asyncio.shield(hedge_task),
                    timeout=max(0.0, as_seconds(remaining(deadline))),
                )
            except asyncio.TimeoutError as err:
                await _cancel_and_reap([hedge_task])
                raise ClassifiedError(ErrorClass.TIMEOUT, "hedge race deadline") from err
            except Exception:
                # Hedge task raised (ClassifiedError, CancelledError, or
                # anything else). Classify via _result_of; do not let the
                # raw exception escape the hedge race -- the caller wants
                # a HedgeOutcome, not a leaked task exception.
                await _cancel_and_reap([hedge_task])
            h_kind, h_result, _ = _result_of(hedge_task, hedge_started)
            if h_kind == "ok":
                await _cancel_and_reap([primary_task])
                return HedgeOutcome(
                    primary_kind=primary_done_result[0],
                    primary_result=primary_done_result[1],
                    primary_started_at=primary_done_result[2],
                    hedge_launched=True,
                    hedge_kind="ok",
                    hedge_result=h_result,
                    hedge_started_at=hedge_started,
                )
            return HedgeOutcome(
                primary_kind=primary_done_result[0],
                primary_result=primary_done_result[1],
                primary_started_at=primary_done_result[2],
                hedge_launched=True,
                hedge_kind="fail",
                hedge_result=h_result,
                hedge_started_at=hedge_started,
            )

        # Unreachable. The branches above (primary-in-done and
        # hedge-in-done) return on every path; the prior ``if
        # primary_done_result is not None`` block handles the only live
        # case where the wait completes with neither task in ``done``.
        # Any future edit that reopens the hole fails loudly here
        # instead of returning None-shaped garbage.
        raise ClassifiedError(ErrorClass.UNKNOWN, "hedge: unreachable state")


# ---------------------------------------------------------------------------
# Streaming hedge
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class _OpenedStream:
    iterator: AsyncIterator[NormalizedChunk]
    mux: StreamMultiplexer
    route_key: RouteKey
    started_at: Monotonic
    first_chunk: NormalizedChunk | None


class _BufferedAsyncIterator:
    """
    Async iterator that prepends a buffered first chunk to a rest stream.

    Implements ``aclose()`` so ``contextlib.aclosing`` can guarantee
    the inner ``rest`` generator's ``finally`` blocks run even when the
    consumer is cancelled mid-iteration. The inner generator (the
    ``stream_mux.wrap`` async generator) holds the budget lease and
    the upstream HTTP connection -- both must be released on every
    exit path, including "consumer hung up."

    Idempotent: a second ``aclose()`` call is a no-op.
    """

    def __init__(
        self,
        first_chunk: NormalizedChunk | None,
        rest: AsyncIterator[NormalizedChunk],
    ) -> None:
        self._first_chunk = first_chunk
        self._rest: AsyncIterator[NormalizedChunk] | None = rest

    def __aiter__(self) -> "_BufferedAsyncIterator":
        return self

    async def __anext__(self) -> NormalizedChunk:
        if self._first_chunk is not None:
            chunk = self._first_chunk
            self._first_chunk = None
            return chunk
        rest = self._rest
        if rest is None:
            raise StopAsyncIteration
        return await anext(rest)

    async def aclose(self) -> None:
        """
        Discard the buffered chunk and close the inner iterator.

        If the inner iterator does not implement ``aclose`` (e.g. a
        plain ``AsyncIterator`` that is not a generator), we still
        discard the buffered chunk and null out the reference so the
        inner object can be GC'd. ``aclose`` failures are logged at
        DEBUG and swallowed -- they must never mask the original
        cancellation that triggered the close.
        """
        self._first_chunk = None
        rest = self._rest
        self._rest = None
        if rest is None:
            return
        aclose_fn = getattr(rest, "aclose", None)
        if aclose_fn is None:
            return
        try:
            await aclose_fn()
        except Exception:
            log.debug("buffered iterator aclose failed", exc_info=True)


async def race_stream_first_chunk(
    *,
    primary_call: Callable[[], Awaitable[StreamOpenResult]],
    hedge_call: Callable[[], Awaitable[StreamOpenResult]],
    ttft_budget: Duration,
    deadline: Monotonic,
) -> StreamRaceResult:
    """
    Race two streams to first chunk.

    Returns ``(winning_iterator, winning_mux, winning_route_key, started_at, hedge_launched)``.
    The losing stream is explicitly cancelled and reaped.

    The returned ``winning_iterator`` is a ``_BufferedAsyncIterator``
    that prepends the first chunk (if any) to the rest of the stream.
    Wrap the caller's consumer in ``contextlib.aclosing`` to ensure
    the iterator's ``aclose()`` propagates to the inner ``stream_mux.wrap``
    generator on cancellation.
    """
    primary_started = now_mono()

    async def _primary():
        return await _open_and_first_chunk(primary_call)

    async def _hedge():
        return await _open_and_first_chunk(hedge_call)

    async with TaskGroup(cancel_on_error=False, raise_first=False) as tg:
        primary_task = tg.spawn(_primary(), name="stream-primary-open")
        try:
            opened = await asyncio.wait_for(
                asyncio.shield(primary_task),
                timeout=as_seconds(ttft_budget),
            )
        except asyncio.TimeoutError:
            # Primary still opening past TTFT. Launch hedge.
            opened = None
            primary_error: ClassifiedError | None = None
        except asyncio.CancelledError:
            raise
        except ClassifiedError as exc:
            await _cancel_and_reap([primary_task])
            opened = None
            primary_error = exc
        except Exception as exc:
            await _cancel_and_reap([primary_task])
            opened = None
            primary_error = ClassifiedError(ErrorClass.UNKNOWN, str(exc))
        else:
            # Primary won on first chunk.
            return (
                _BufferedAsyncIterator(opened.first_chunk, opened.iterator),
                opened.mux,
                opened.route_key,
                primary_started,
                False,
            )

        # Primary timed out or fast-failed. Launch hedge.
        hedge_started = now_mono()
        hedge_task = tg.spawn(_hedge(), name="stream-hedge-open")
        tasks = [hedge_task] if primary_error is not None else [primary_task, hedge_task]
        done, _ = await asyncio.wait(
            tasks,
            return_when=asyncio.FIRST_COMPLETED,
            timeout=max(0.0, as_seconds(remaining(deadline))),
        )
        if not done:
            await _cancel_and_reap(tasks)
            raise ClassifiedError(ErrorClass.TIMEOUT, "stream hedge race deadline")

        for task in done:
            if task is primary_task and primary_error is not None:
                continue
            opened = _stream_result(
                task,
                primary_started if task is primary_task else hedge_started,
            )
            if isinstance(opened, ClassifiedError):
                if task is primary_task:
                    primary_error = opened
                continue
            # Winner found. Cancel the rest.
            pending = [other for other in tasks if other is not task]
            await _cleanup_stream_losers(pending)
            started = primary_started if task is primary_task else hedge_started
            return (
                _BufferedAsyncIterator(opened.first_chunk, opened.iterator),
                opened.mux,
                opened.route_key,
                started,
                True,
            )

        last_exc = _first_exception(done)
        raise (
            last_exc
            if isinstance(last_exc, ClassifiedError)
            else ClassifiedError(ErrorClass.UNKNOWN, str(last_exc))
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
async def _open_and_first_chunk(
    open_call: Callable[[], Awaitable[StreamOpenResult]],
) -> _OpenedStream:
    """
    Open the stream and read exactly one chunk. The first chunk is
    prepended to the returned iterator so the caller doesn't lose the
    race-startup latency.

    If the stream is immediately empty (``StopAsyncIteration``), the
    first chunk is ``None`` and the caller treats it as an empty
    response downstream.
    """
    stream_iter, mux, started_at = await open_call()
    first_chunk: NormalizedChunk | None = None
    try:
        first_chunk = await anext(stream_iter)
    except StopAsyncIteration:
        first_chunk = None
    route_key = mux.route_key
    if route_key is None:
        raise ClassifiedError(ErrorClass.UNKNOWN, "stream mux missing route key")
    return _OpenedStream(stream_iter, mux, route_key, started_at, first_chunk)


def _result_of(
    task: asyncio.Task[T],
    fallback_started: Monotonic,
) -> tuple[str, T, Monotonic]:
    """Extract a sync hedge task result or classify its error."""
    if task.cancelled():
        return ("fail", ClassifiedError(ErrorClass.TIMEOUT, "cancelled"), fallback_started)
    exc = task.exception()
    if exc is not None:
        if isinstance(exc, ClassifiedError):
            return ("fail", exc, fallback_started)
        return ("fail", ClassifiedError(ErrorClass.UNKNOWN, str(exc)), fallback_started)
    return task.result()


def _stream_result(
    task: asyncio.Task[T],
    fallback_started: Monotonic,
) -> T | ClassifiedError:
    """Extract the result of a completed task, or classify its error."""
    if task.cancelled():
        return ClassifiedError(ErrorClass.TIMEOUT, "cancelled")
    exc = task.exception()
    if exc is not None:
        if isinstance(exc, ClassifiedError):
            return exc
        return ClassifiedError(ErrorClass.UNKNOWN, str(exc))
    return task.result()


def _first_exception(tasks: list[asyncio.Task[T]]) -> BaseException | None:
    """Return the first real exception from a list of completed tasks."""
    for task in tasks:
        if task.cancelled():
            return ClassifiedError(ErrorClass.TIMEOUT, "cancelled")
        try:
            exc = task.exception()
        except asyncio.CancelledError:
            return ClassifiedError(ErrorClass.TIMEOUT, "cancelled")
        if exc is not None:
            return exc
    return None


async def _cancel_and_reap(tasks: list[asyncio.Task[T]]) -> None:
    """
    Cancel any unfinished tasks in the list and await their termination.

    Reaping is required so that the cancelled tasks' ``finally`` blocks
    (budget report, upstream close) run before this function returns.
    Without ``asyncio.gather(..., return_exceptions=True)``, the cancel
    would be fire-and-forget and the budget would lie.
    """
    for task in tasks:
        if not task.done():
            task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


async def _cleanup_stream_losers(tasks: list[asyncio.Task]) -> None:
    # Cancel still-running open-tasks, then explicitly aclose() any that had
    # ALREADY finished opening a real stream (asyncio.wait can return >1 done
    # in the same tick). Those hold a lease+key+socket that cancel() won't free.
    for t in tasks:
        if not t.done():
            t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    for t in tasks:
        if t.cancelled():
            continue
        if t.exception() is not None:
            continue
        opened = t.result()  # _OpenedStream
        aclose = getattr(getattr(opened, "iterator", None), "aclose", None)
        if aclose is not None:
            try:
                await aclose()  # GeneratorExit -> lease released + outcome reported
            except Exception:
                log.debug("stream loser aclose failed", exc_info=True)


# ---------------------------------------------------------------------------
# Public: open a single stream and surface immediate failures
# ---------------------------------------------------------------------------
async def open_stream_with_first_chunk(
    open_call: Callable[[], Awaitable[StreamOpenResult]],
) -> tuple[AsyncIterator[NormalizedChunk], StreamMultiplexer, Monotonic]:
    """
    Open a single stream and surface immediate failures.

    Used by cascade strategies where we want the first-chunk read to
    either succeed (return the iterator) or raise (so the cascade can
    fall through to the next candidate). An empty stream (``first_chunk
    is None``) is not treated as a failure here -- the downstream
    consumer will detect it via the ``any_content`` check in
    ``stream_mux.wrap``.

    The returned iterator is a ``_BufferedAsyncIterator`` and the returned
    mux is available for tool finalization. Wrap the consumer in
    ``contextlib.aclosing`` to guarantee the inner ``stream_mux.wrap``
    generator is closed on cancellation.
    """
    opened = await _open_and_first_chunk(open_call)
    return (
        _BufferedAsyncIterator(opened.first_chunk, opened.iterator),
        opened.mux,
        opened.started_at,
    )
