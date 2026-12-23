"""race_hedge sync branch matrix: primary-ok-fast, primary-slow->hedge-ok,
both-fail. Uses tiny ttft/deadline so slow-primary deterministically yields."""

from __future__ import annotations

import asyncio

from kernel.clock import deadline_in, duration, now_mono
from kernel.errors import ClassifiedError, ErrorClass
from orchestration.hedge import race_hedge

from .conftest import run


def _ok(val):
    async def call():
        return ("ok", val, now_mono())

    return call


def _slow_ok(val, delay):
    async def call():
        await asyncio.sleep(delay)
        return ("ok", val, now_mono())

    return call


def _fail(cls):
    async def call():
        return ("fail", ClassifiedError(cls, "x"), now_mono())

    return call


def test_primary_ok_no_hedge():
    async def scenario():
        return await race_hedge(
            primary_call=_ok("P"),
            hedge_call=_ok("H"),
            ttft_budget=duration(5.0),
            deadline=deadline_in(duration(30.0)),
        )

    out = run(scenario())
    assert out.primary_kind == "ok"
    assert out.primary_result == "P"
    assert out.hedge_launched is False


def test_primary_slow_hedge_wins():
    async def scenario():
        return await race_hedge(
            primary_call=_slow_ok("P", 5.0),  # far past ttft
            hedge_call=_ok("H"),
            ttft_budget=duration(0.02),
            deadline=deadline_in(duration(2.0)),
        )

    out = run(scenario())
    assert out.hedge_launched is True
    assert out.hedge_kind == "ok"
    assert out.hedge_result == "H"


def test_both_fail_raises_or_reports():
    async def scenario():
        return await race_hedge(
            primary_call=_fail(ErrorClass.TIMEOUT),
            hedge_call=_fail(ErrorClass.UPSTREAM_5XX),
            ttft_budget=duration(0.02),
            deadline=deadline_in(duration(2.0)),
        )

    out = run(scenario())
    assert out.primary_kind == "fail"
    assert out.hedge_launched is True
    assert out.hedge_kind == "fail"
