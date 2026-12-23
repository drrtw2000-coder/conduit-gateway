import asyncio
import random

import pytest

from kernel.clock import deadline_in, duration
from kernel.concurrency import (
    BoundedAsyncQueue,
    FairSemaphore,
    OverflowPolicy,
    QueueClosed,
    QueueFull,
    RingBuffer,
    TaskGroup,
)


async def test_queue_block_policy_blocks_then_drains() -> None:
    q: BoundedAsyncQueue[int] = BoundedAsyncQueue(capacity=2)
    await q.put(1)
    await q.put(2)

    async def producer() -> None:
        await q.put(3)

    async def consumer() -> int:
        await asyncio.sleep(0.05)
        return await q.get()

    p_task = asyncio.create_task(producer())
    c_task = asyncio.create_task(consumer())
    consumed = await c_task
    await p_task

    assert consumed == 1
    assert q.size == 2


async def test_queue_drop_newest_policy() -> None:
    q: BoundedAsyncQueue[int] = BoundedAsyncQueue(capacity=2, policy=OverflowPolicy.DROP_NEWEST)
    q.put_nowait(1)
    q.put_nowait(2)
    q.put_nowait(3)
    assert q.dropped == 1
    assert q.size == 2


async def test_queue_drop_oldest_policy() -> None:
    q: BoundedAsyncQueue[int] = BoundedAsyncQueue(capacity=2, policy=OverflowPolicy.DROP_OLDEST)
    q.put_nowait(1)
    q.put_nowait(2)
    q.put_nowait(3)
    assert q.dropped == 1
    assert await q.get() == 2
    assert await q.get() == 3


async def test_queue_put_nowait_full_raises() -> None:
    q: BoundedAsyncQueue[int] = BoundedAsyncQueue(capacity=1)
    q.put_nowait(1)
    with pytest.raises(QueueFull):
        q.put_nowait(2)


async def test_queue_close_then_drain() -> None:
    q: BoundedAsyncQueue[int] = BoundedAsyncQueue(capacity=4)
    await q.put(1)
    await q.put(2)
    q.close()
    assert await q.get() == 1
    assert await q.get() == 2
    with pytest.raises(QueueClosed):
        await q.get()


async def test_queue_put_after_close_raises() -> None:
    q: BoundedAsyncQueue[int] = BoundedAsyncQueue(capacity=1)
    q.close()
    with pytest.raises(QueueClosed):
        q.put_nowait(1)


def test_ring_buffer_fills_then_overwrites() -> None:
    rb: RingBuffer[int] = RingBuffer(capacity=3)
    rb.push(1)
    rb.push(2)
    assert rb.snapshot() == [1, 2]
    rb.push(3)
    rb.push(4)
    assert rb.snapshot() == [2, 3, 4]
    assert rb.total_written == 4


async def test_fair_semaphore_fifo_order() -> None:
    sem = FairSemaphore(capacity=1)
    await sem.acquire()
    order: list[int] = []

    async def w(n: int) -> None:
        await sem.acquire()
        order.append(n)
        sem.release()

    tasks = [asyncio.create_task(w(i)) for i in range(5)]
    await asyncio.sleep(0.01)
    sem.release()
    await asyncio.gather(*tasks)
    assert order == [0, 1, 2, 3, 4]


async def test_fair_semaphore_deadline() -> None:
    sem = FairSemaphore(capacity=1)
    await sem.acquire()
    deadline = deadline_in(duration(0.05))
    with pytest.raises(TimeoutError):
        await sem.acquire(deadline=deadline)


async def test_fair_semaphore_resize_wakes_waiters() -> None:
    sem = FairSemaphore(capacity=1)
    await sem.acquire()
    acquired: list[int] = []

    async def w(n: int) -> None:
        await sem.acquire()
        acquired.append(n)

    tasks = [asyncio.create_task(w(i)) for i in range(3)]
    await asyncio.sleep(0.01)
    sem.resize(4)
    await asyncio.sleep(0.05)
    assert sorted(acquired) == [0, 1, 2]
    for t in tasks:
        t.cancel()


async def test_task_group_runs_and_collects_errors() -> None:
    async def good() -> int:
        await asyncio.sleep(0.01)
        return 1

    async def bad() -> None:
        await asyncio.sleep(0.01)
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        async with TaskGroup() as tg:
            tg.spawn(good(), name="g")
            tg.spawn(bad(), name="b")


async def test_task_group_cancel_on_error_cancels_siblings() -> None:
    cancelled: list[str] = []

    async def slow(name: str) -> None:
        try:
            await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            cancelled.append(name)
            raise

    async def fail() -> None:
        await asyncio.sleep(0.01)
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        async with TaskGroup(cancel_on_error=True) as tg:
            tg.spawn(slow("a"), name="a")
            tg.spawn(slow("b"), name="b")
            tg.spawn(fail(), name="c")
    assert sorted(cancelled) == ["a", "b"]


async def test_release_wake_handoff_no_overfill() -> None:
    """H9: T3 acquiring after T1 release but before T2 resumes must NOT take
    the slot that was handed to T2. T2 still owns it (synchronously incremented
    in _wake_one). Without the handoff fix, _in_use briefly reads 0 in T3's
    fast path and T3 steals T2's slot, yielding _in_use == 2 on a cap-1 sem.
    """
    sem = FairSemaphore(capacity=1)
    await sem.acquire()
    assert sem._in_use == 1

    t2_acquired = asyncio.Event()
    t3_acquired = asyncio.Event()
    t3_should_be_queued = asyncio.Event()

    async def t2() -> None:
        await sem.acquire()
        t2_acquired.set()
        # Hold the slot long enough to observe over-fill if it occurs.
        await asyncio.sleep(0.05)
        sem.release()

    t2_task = asyncio.create_task(t2())
    # Let T2 reach `await fut` and register in _waiters.
    await asyncio.sleep(0)
    assert len(sem._waiters) == 1

    async def t3() -> None:
        # T1 has not released yet — T3 must queue.
        await sem.acquire()
        t3_acquired.set()

    t3_task = asyncio.create_task(t3())
    await asyncio.sleep(0)
    # T3 must be queued, not in fast path.
    assert len(sem._waiters) == 2
    assert sem._in_use == 1  # T1 still holds; T2 + T3 both queued

    # Release T1: this is the dangerous moment on the OLD code — T2 is handed
    # off but hasn't resumed. _in_use drops to 0; T3 (still pending acquire)
    # is in _waiters (correct under handoff: T3 is also still queued, because
    # the old code had already appended T3 to _waiters). Under the handoff fix
    # _in_use goes 1->0 in release, then _wake_one bumps to 1 synchronously.
    sem.release()
    # Yield enough for T2 to resume and increment... but under the FIX, T2 does
    # NOT increment (handoff already counted it). _in_use must remain 1, and T3
    # must still be queued.
    await asyncio.sleep(0)
    assert sem._in_use == 1, f"overfill: _in_use={sem._in_use}"
    assert len(sem._waiters) == 1, f"fast-path stole the slot; _waiters={sem._waiters}"
    assert not t3_acquired.is_set()

    # T2 finishes and releases -> T3 proceeds.
    await t2_task
    assert t2_acquired.is_set()
    await t3_task
    assert t3_acquired.is_set()
    assert sem._in_use == 1  # T3 still holds


async def test_cancel_after_handoff_returns_slot() -> None:
    """H9: A waiter that was handed the slot (fut.set_result fired) and is
    then cancelled before it can resume from the await must NOT leak the
    slot. The acquire() BaseException handler must detect fut.done() (the
    handoff) and decrement + wake the next.
    """
    sem = FairSemaphore(capacity=1)
    await sem.acquire()

    t2_cancelled = asyncio.Event()

    async def t2() -> None:
        try:
            await sem.acquire()
        except asyncio.CancelledError:
            t2_cancelled.set()
            raise

    t2_task = asyncio.create_task(t2())
    await asyncio.sleep(0)
    assert len(sem._waiters) == 1
    assert sem._in_use == 1

    # Hand the slot to T2.
    sem.release()
    # Without yielding, cancel T2. The fut was just set_result'd by
    # _wake_one, but T2's coroutine hasn't been scheduled to resume yet.
    # The cancel + the pending resume race: if the cancel is observed
    # first (or T2 resumes, sees the cancel, and unwinds), the acquire
    # coroutine's BaseException handler runs with fut.done() == True,
    # and must return the slot.
    t2_task.cancel()
    try:
        await t2_task
    except asyncio.CancelledError:
        pass

    # T2 was handed the slot and then cancelled -> the acquire() BaseException
    # handler must decrement and wake the next. _in_use should be 0.
    assert sem._in_use == 0, f"slot leaked: _in_use={sem._in_use}"

    # T3 should now acquire without deadlock.
    t3_acquired = asyncio.Event()

    async def t3() -> None:
        await sem.acquire()
        t3_acquired.set()

    t3_task = asyncio.create_task(t3())
    await asyncio.sleep(0)
    assert t3_acquired.is_set()
    assert sem._in_use == 1
    t3_task.cancel()
    try:
        await t3_task
    except (asyncio.CancelledError, BaseException):
        pass
    sem.release()
    assert sem._in_use == 0


async def test_resize_handoff_exact_wake() -> None:
    """H9: cap 1->3 with 3 waiters. After resize, exactly 2 should be handed
    slots synchronously; the 3rd remains queued. A 4th acquirer interleaving
    after resize must not steal one of the handed-off slots.
    """
    sem = FairSemaphore(capacity=1)
    holder_release = asyncio.Event()

    async def holder() -> None:
        await sem.acquire()
        await holder_release.wait()
        sem.release()

    holder_task = asyncio.create_task(holder())
    await asyncio.sleep(0)
    assert sem._in_use == 1

    acquired: list[int] = []
    enter_events = [asyncio.Event() for _ in range(3)]

    async def w(n: int) -> None:
        await sem.acquire()
        acquired.append(n)
        enter_events[n].set()
        # Hold the slot.
        try:
            await asyncio.sleep(1.0)
        finally:
            sem.release()

    tasks = [asyncio.create_task(w(i)) for i in range(3)]
    await asyncio.sleep(0)
    assert len(sem._waiters) == 3
    assert sem._in_use == 1

    # Resize to 3 -> available = 2; 2 should be handed off, 1 remains queued.
    sem.resize(3)
    # Yield so the 2 handed-off coroutines resume (they won't re-increment).
    await asyncio.sleep(0)
    assert sem._in_use == 3, f"expected 3 in use (1 holder + 2 handoffs), got {sem._in_use}"
    assert len(sem._waiters) == 1, f"expected 1 waiter left, got {len(sem._waiters)}"

    # T4 interleaves now: under the OLD code, after resize pops 2 waiters
    # without incrementing _in_use, the fast path could see _in_use < capacity
    # and the handoff slots were not yet accounted for, leading to over-subscribe
    # on the next acquire if the timing happened between set_result and the
    # woken coroutine's post-await increment. Under the FIX, _in_use is bumped
    # synchronously in resize so this can't happen.
    t4_acquired = asyncio.Event()

    async def t4() -> None:
        await sem.acquire()
        t4_acquired.set()
        try:
            await asyncio.sleep(1.0)
        finally:
            sem.release()

    t4_task = asyncio.create_task(t4())
    await asyncio.sleep(0)
    # T4 must queue (we have 1 holder + 2 handed off = 3, capacity = 3).
    assert not t4_acquired.is_set()
    assert sem._in_use == 3
    assert len(sem._waiters) == 2  # 3rd original waiter + T4

    # The handed-off 2 acquired.
    assert len(acquired) == 2, f"expected 2 handed-off, got {acquired}"

    # Clean up: release the original holder, then cancel the rest. Each cancel
    # triggers `finally: sem.release()` which decrements and wakes next.
    holder_release.set()
    for t in tasks:
        t.cancel()
    t4_task.cancel()
    for t in tasks + [t4_task]:
        try:
            await t
        except (asyncio.CancelledError, BaseException):
            pass
    holder_task.cancel()
    try:
        await holder_task
    except (asyncio.CancelledError, BaseException):
        pass
    # After all clean up, _in_use should be 0.
    assert sem._in_use == 0, f"final _in_use={sem._in_use}"


async def test_randomized_stress_handoff_invariant() -> None:
    """H9: Under arbitrary acquire/release/cancel interleave, the invariant
    `0 <= _in_use <= capacity` must hold at every observation point, and
    concurrent-holder count must never exceed capacity.
    """
    capacity = 3
    n_tasks = 30
    sem = FairSemaphore(capacity=capacity)
    rng = random.Random(0xC0FFEE)
    in_flight = 0
    max_in_flight = 0
    overfill_violations: list[int] = []
    held = asyncio.Event()
    all_done = asyncio.Event()

    async def worker(idx: int) -> None:
        nonlocal in_flight, max_in_flight
        # Stagger start to create queueing pressure.
        await asyncio.sleep(rng.random() * 0.01)
        acquired = False
        try:
            try:
                await asyncio.wait_for(sem.acquire(), timeout=2.0)
            except asyncio.TimeoutError:
                return
            acquired = True
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            if in_flight > capacity:
                overfill_violations.append(in_flight)
            # Hold for a short random time; occasionally get cancelled.
            await asyncio.sleep(rng.random() * 0.02)
        except asyncio.CancelledError:
            pass
        finally:
            if acquired:
                in_flight -= 1
                sem.release()

    tasks = [asyncio.create_task(worker(i)) for i in range(n_tasks)]
    # Run for a bounded wall-clock window.
    done, pending = await asyncio.wait(tasks, timeout=3.0)
    for t in pending:
        t.cancel()
    for t in pending:
        try:
            await t
        except (asyncio.CancelledError, BaseException):
            pass

    assert not overfill_violations, f"over-subscription observed: {overfill_violations}"
    assert max_in_flight <= capacity, (
        f"max concurrent holders {max_in_flight} > capacity {capacity}"
    )
    assert sem._in_use == 0, f"_in_use leaked: {sem._in_use}"
