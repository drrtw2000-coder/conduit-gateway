from __future__ import annotations

import asyncio
import collections
import contextlib
from dataclasses import dataclass
from enum import StrEnum
from typing import Coroutine, Generic, TypeVar

from kernel.clock import Monotonic, as_seconds, remaining

__all__ = [
    "BoundedAsyncQueue",
    "FairSemaphore",
    "OverflowPolicy",
    "QueueClosed",
    "QueueFull",
    "RingBuffer",
    "TaskGroup",
    "spawn_task",
]

T = TypeVar("T")


class OverflowPolicy(StrEnum):
    BLOCK = "block"
    DROP_NEWEST = "drop_newest"
    DROP_OLDEST = "drop_oldest"


class QueueClosed(Exception):
    pass


class QueueFull(Exception):
    pass


class BoundedAsyncQueue(Generic[T]):
    __slots__ = (
        "_capacity",
        "_closed",
        "_dropped",
        "_getters",
        "_items",
        "_policy",
        "_putters",
    )

    def __init__(self, capacity: int, policy: OverflowPolicy = OverflowPolicy.BLOCK) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self._capacity = capacity
        self._policy = policy
        self._items: collections.deque[T] = collections.deque()
        self._getters: collections.deque[asyncio.Future[None]] = collections.deque()
        self._putters: collections.deque[asyncio.Future[None]] = collections.deque()
        self._closed = False
        self._dropped = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def size(self) -> int:
        return len(self._items)

    @property
    def dropped(self) -> int:
        return self._dropped

    @property
    def is_closed(self) -> bool:
        return self._closed

    async def put(self, item: T) -> None:
        if self._closed:
            raise QueueClosed()
        if len(self._items) >= self._capacity:
            if self._policy == OverflowPolicy.DROP_NEWEST:
                self._dropped += 1
                return
            if self._policy == OverflowPolicy.DROP_OLDEST:
                self._items.popleft()
                self._dropped += 1
            else:
                fut = asyncio.get_running_loop().create_future()
                self._putters.append(fut)
                try:
                    await fut
                except BaseException:
                    with contextlib.suppress(ValueError):
                        self._putters.remove(fut)
                    raise
                if self._closed:
                    raise QueueClosed()
        self._items.append(item)
        self._wake_one_getter()

    def put_nowait(self, item: T) -> None:
        if self._closed:
            raise QueueClosed()
        if len(self._items) >= self._capacity:
            if self._policy == OverflowPolicy.DROP_NEWEST:
                self._dropped += 1
                return
            if self._policy == OverflowPolicy.DROP_OLDEST:
                self._items.popleft()
                self._dropped += 1
            else:
                raise QueueFull()
        self._items.append(item)
        self._wake_one_getter()

    async def get(self) -> T:
        while not self._items:
            if self._closed:
                raise QueueClosed()
            fut = asyncio.get_running_loop().create_future()
            self._getters.append(fut)
            try:
                await fut
            except BaseException:
                with contextlib.suppress(ValueError):
                    self._getters.remove(fut)
                raise
        item = self._items.popleft()
        self._wake_one_putter()
        return item

    async def put_with_deadline(self, item: T, deadline: Monotonic) -> None:
        """Put an item, blocking if full, with a deadline timeout.

        Raises ``TimeoutError`` if the item cannot be enqueued before the
        deadline (e.g. because no consumer is draining). The item is never
        enqueued on timeout, so the caller's lease remains valid for
        retry.
        """
        if self._closed:
            raise QueueClosed()
        if len(self._items) >= self._capacity:
            if self._policy == OverflowPolicy.DROP_NEWEST:
                self._dropped += 1
                return
            if self._policy == OverflowPolicy.DROP_OLDEST:
                self._items.popleft()
                self._dropped += 1
            else:
                timeout = max(0.0, as_seconds(remaining(deadline)))
                fut = asyncio.get_running_loop().create_future()
                self._putters.append(fut)
                try:
                    await asyncio.wait_for(fut, timeout=timeout)
                except asyncio.TimeoutError:
                    with contextlib.suppress(ValueError):
                        self._putters.remove(fut)
                    raise TimeoutError("queue put exceeded deadline") from None
                except BaseException:
                    with contextlib.suppress(ValueError):
                        self._putters.remove(fut)
                    if not fut.cancelled():
                        self._wake_one_putter()
                    raise
                if self._closed:
                    raise QueueClosed()
        self._items.append(item)
        self._wake_one_getter()

    async def get_with_deadline(self, deadline: Monotonic) -> T:
        timeout = max(0.0, as_seconds(remaining(deadline)))
        try:
            return await asyncio.wait_for(self.get(), timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise TimeoutError("queue get exceeded deadline") from exc

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for fut in self._getters:
            if not fut.done():
                fut.set_result(None)
        for fut in self._putters:
            if not fut.done():
                fut.set_result(None)
        self._getters.clear()
        self._putters.clear()

    def _wake_one_getter(self) -> None:
        while self._getters:
            fut = self._getters.popleft()
            if not fut.done():
                fut.set_result(None)
                return

    def _wake_one_putter(self) -> None:
        while self._putters:
            fut = self._putters.popleft()
            if not fut.done():
                fut.set_result(None)
                return


class RingBuffer(Generic[T]):
    __slots__ = ("_buf", "_capacity", "_total_written", "_write_idx")

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self._capacity = capacity
        self._buf: list[T | None] = [None] * capacity
        self._write_idx = 0
        self._total_written = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def total_written(self) -> int:
        return self._total_written

    def push(self, item: T) -> None:
        self._buf[self._write_idx] = item
        self._write_idx = (self._write_idx + 1) % self._capacity
        self._total_written += 1

    def snapshot(self) -> list[T]:
        if self._total_written < self._capacity:
            return [x for x in self._buf[: self._write_idx] if x is not None]
        return [
            *(x for x in self._buf[self._write_idx :] if x is not None),
            *(x for x in self._buf[: self._write_idx] if x is not None),
        ]


class FairSemaphore:
    __slots__ = ("_capacity", "_in_use", "_waiters")

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self._capacity = capacity
        self._in_use = 0
        self._waiters: collections.deque[asyncio.Future[None]] = collections.deque()

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def available(self) -> int:
        return max(0, self._capacity - self._in_use)

    async def acquire(self, deadline: Monotonic | None = None) -> None:
        if self._in_use < self._capacity and not self._waiters:
            self._in_use += 1
            return

        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._waiters.append(fut)

        try:
            if deadline is not None:
                timeout = max(0.0, as_seconds(remaining(deadline)))
                await asyncio.wait_for(fut, timeout=timeout)
            else:
                await fut
        except asyncio.TimeoutError as exc:
            with contextlib.suppress(ValueError):
                self._waiters.remove(fut)
            raise TimeoutError("semaphore acquire exceeded deadline") from exc
        except BaseException:
            if fut.done() and not fut.cancelled():
                # We were HANDED the slot at wake time, but are exiting with
                # an error/cancel. Return the slot and pass it on to the next
                # waiter. No double-decrement: the queued-but-not-handed case
                # is handled by the else branch.
                self._in_use -= 1
                self._wake_one()
            else:
                with contextlib.suppress(ValueError):
                    self._waiters.remove(fut)
            raise

    def release(self) -> None:
        if self._in_use <= 0:
            raise RuntimeError("FairSemaphore released more times than acquired")
        self._in_use -= 1
        self._wake_one()

    def resize(self, new_capacity: int) -> None:
        if new_capacity < 1:
            raise ValueError("capacity must be >= 1")
        self._capacity = new_capacity

        # H9 handoff: increment _in_use synchronously at wake time so no
        # interleaving acquirer can steal a slot between set_result and the
        # woken coroutine resuming (see _wake_one).
        available = max(0, self._capacity - self._in_use)
        woken = 0
        while woken < available and self._waiters:
            fut = self._waiters.popleft()
            if not fut.done():
                self._in_use += 1
                fut.set_result(None)
                woken += 1
            # If fut.done() (cancelled), we simply loop to try the next waiter

    def _wake_one(self) -> bool:
        while self._waiters:
            fut = self._waiters.popleft()
            if not fut.done():
                self._in_use += 1
                fut.set_result(None)
                return True
        return False


@dataclass(slots=True)
class _SpawnedTask:
    name: str
    task: asyncio.Task[object]


class TaskGroup:
    def __init__(self, *, cancel_on_error: bool = True, raise_first: bool = True) -> None:
        self._tasks: list[_SpawnedTask] = []
        self._cancel_on_error = cancel_on_error
        self._raise_first = raise_first
        self._errors: list[BaseException] = []

    def spawn(self, coro: Coroutine[object, object, object], *, name: str) -> asyncio.Task[object]:
        task = asyncio.create_task(coro, name=name)
        self._tasks.append(_SpawnedTask(name=name, task=task))
        return task

    @property
    def errors(self) -> list[BaseException]:
        return list(self._errors)

    async def __aenter__(self) -> "TaskGroup":
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: object,
    ) -> bool:
        if exc is not None:
            self._cancel_all()
            await self._reap_all()
            return False

        tasks = {t.task for t in self._tasks}
        if tasks:
            done, _ = await asyncio.wait(
                tasks,
                return_when=asyncio.FIRST_EXCEPTION
                if self._cancel_on_error
                else asyncio.ALL_COMPLETED,
            )
            for t in self._tasks:
                if t.task in done and not t.task.cancelled():
                    e = t.task.exception()
                    if e is not None:
                        self._errors.append(e)

            if self._errors and self._cancel_on_error:
                self._cancel_all()
                await self._reap_all()

        if self._raise_first and self._errors:
            raise self._errors[0]
        return False

    def _cancel_all(self) -> None:
        for t in self._tasks:
            if not t.task.done():
                t.task.cancel()

    async def _reap_all(self) -> None:
        if not self._tasks:
            return
        await asyncio.gather(
            *(t.task for t in self._tasks),
            return_exceptions=True,
        )


def spawn_task(coro: Coroutine[object, object, T], *, name: str) -> asyncio.Task[T]:
    """Create a detached, long-lived task on the running loop.

    This is the one sanctioned ``asyncio.create_task`` call site outside
    structured concurrency: use it for background loops that outlive the
    caller's scope, where a ``TaskGroup`` cannot express the lifetime.
    Prefer ``TaskGroup`` for scoped fan-out.
    """
    return asyncio.create_task(coro, name=name)
