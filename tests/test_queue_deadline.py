"""BoundedAsyncQueue.put_with_deadline: returns fast when space exists,
raises TimeoutError past deadline when full (the mechanism that frees the lease)."""

from __future__ import annotations

from kernel.clock import deadline_in, duration
from kernel.concurrency import BoundedAsyncQueue, OverflowPolicy

from .conftest import run


def test_put_fast_when_space():
    async def scenario():
        q: BoundedAsyncQueue[int] = BoundedAsyncQueue(capacity=4, policy=OverflowPolicy.BLOCK)
        await q.put_with_deadline(1, deadline_in(duration(30.0)))
        return q.size

    assert run(scenario()) == 1


def test_put_blocks_then_times_out_when_full():
    async def scenario():
        q: BoundedAsyncQueue[int] = BoundedAsyncQueue(capacity=1, policy=OverflowPolicy.BLOCK)
        await q.put_with_deadline(1, deadline_in(duration(30.0)))  # fills it
        raised = False
        try:
            await q.put_with_deadline(2, deadline_in(duration(0.04)))  # no consumer -> times out
        except TimeoutError:
            raised = True
        return raised, q.size

    raised, size = run(scenario())
    assert raised is True
    assert size == 1  # blocked item never enqueued


def test_put_unblocks_when_consumer_drains():
    async def scenario():
        import asyncio

        q: BoundedAsyncQueue[int] = BoundedAsyncQueue(capacity=1, policy=OverflowPolicy.BLOCK)
        await q.put_with_deadline(1, deadline_in(duration(30.0)))

        async def drain():
            await asyncio.sleep(0.01)
            return await q.get()

        drainer = asyncio.create_task(drain())
        await q.put_with_deadline(2, deadline_in(duration(1.0)))  # succeeds once drainer pops
        first = await drainer
        return first, q.size

    first, size = run(scenario())
    assert first == 1
    assert size == 1  # item 2 now resident
