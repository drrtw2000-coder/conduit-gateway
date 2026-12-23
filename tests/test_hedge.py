"""Directly validates _cleanup_stream_losers (the hedge-loser leak fix) and the
fast-primary path of race_stream_first_chunk (hedge must not launch)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from kernel.clock import deadline_in, duration, now_mono
from kernel.identity import RouteKey
from kernel.types import NormalizedChunk
from orchestration.hedge import _cleanup_stream_losers, race_stream_first_chunk

from .conftest import run


class RecordingIter:
    def __init__(self):
        self.closed = False

    async def aclose(self):
        self.closed = True


def test_cleanup_acloses_already_opened_loser():
    async def scenario():
        it = RecordingIter()

        async def make_opened():
            return SimpleNamespace(iterator=it)

        t = asyncio.create_task(make_opened())
        await asyncio.sleep(0)  # let it finish (task is 'done')
        await _cleanup_stream_losers([t])
        return it.closed

    assert run(scenario()) is True  # done-but-open loser MUST be aclosed


def test_cleanup_cancels_running_loser():
    async def scenario():
        async def never():
            await asyncio.sleep(100)

        t = asyncio.create_task(never())
        await asyncio.sleep(0)
        await _cleanup_stream_losers([t])
        return t.cancelled()

    assert run(scenario()) is True


def test_cleanup_tolerates_failed_loser():
    async def scenario():
        async def boom():
            raise ValueError("open failed")

        t = asyncio.create_task(boom())
        await asyncio.sleep(0)
        await _cleanup_stream_losers([t])  # must not raise, no aclose attempted
        return True

    assert run(scenario()) is True


class FakeMux:
    def __init__(self, rk):
        self.route_key = rk


async def _gen(chunks):
    for c in chunks:
        yield c


def test_fast_primary_does_not_launch_hedge():
    async def scenario():
        hedge_called = {"v": False}

        async def primary_open():
            return (
                _gen([NormalizedChunk(content_delta="hi")]),
                FakeMux(RouteKey("Groq/m")),
                now_mono(),
            )

        async def hedge_open():
            hedge_called["v"] = True
            return (
                _gen([NormalizedChunk(content_delta="no")]),
                FakeMux(RouteKey("Cerebras/m")),
                now_mono(),
            )

        it, mux, rk, started, launched = await race_stream_first_chunk(
            primary_call=primary_open,
            hedge_call=hedge_open,
            ttft_budget=duration(5.0),
            deadline=deadline_in(duration(30.0)),
        )
        first = await it.__anext__()
        return launched, hedge_called["v"], first.content_delta

    launched, hedge_called, first = run(scenario())
    assert launched is False
    assert hedge_called is False
    assert first == "hi"
