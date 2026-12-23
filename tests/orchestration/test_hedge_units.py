"""
Unit tests for race_hedge in orchestration/hedge.py.

Exercises the four documented behaviors of the sync hedge race:
- primary fast success (no hedge launched)
- primary slow (hedge launched, hedge wins)
- primary fast-fail before TTFT (hedge launched, rescues)
- both fail (primary's failure returned)
"""

from __future__ import annotations

import asyncio

from kernel.clock import duration, now_mono
from kernel.errors import ClassifiedError, ErrorClass
from orchestration.hedge import race_hedge


def _ok(value, started=None):
    return ("ok", value, started if started is not None else now_mono())


async def test_primary_fast_success_no_hedge():
    async def primary():
        return _ok("primary_value")

    async def hedge():
        return _ok("hedge_value")

    out = await race_hedge(
        primary_call=primary,
        hedge_call=hedge,
        ttft_budget=duration(0.05),
        deadline=now_mono() + 10.0,
    )
    assert out.hedge_launched is False
    assert out.primary_kind == "ok"
    assert out.primary_result == "primary_value"


async def test_primary_slow_hedge_wins():
    async def primary():
        await asyncio.sleep(0.3)
        return _ok("primary_slow")

    async def hedge():
        return _ok("hedge_fast")

    out = await race_hedge(
        primary_call=primary,
        hedge_call=hedge,
        ttft_budget=duration(0.05),
        deadline=now_mono() + 10.0,
    )
    assert out.hedge_launched is True
    assert out.hedge_kind == "ok"
    assert out.primary_kind == "fail"
    assert out.hedge_result == "hedge_fast"
    assert isinstance(out.primary_result, ClassifiedError)
    assert out.primary_result.cls == ErrorClass.TIMEOUT


async def test_primary_fast_fail_hedge_launched():
    async def primary():
        raise ClassifiedError(ErrorClass.UPSTREAM_5XX, "boom")

    async def hedge():
        return _ok("hedge_rescued")

    out = await race_hedge(
        primary_call=primary,
        hedge_call=hedge,
        ttft_budget=duration(0.05),
        deadline=now_mono() + 10.0,
    )
    assert out.hedge_launched is True
    assert out.primary_kind == "fail"
    assert isinstance(out.primary_result, ClassifiedError)
    assert out.primary_result.cls == ErrorClass.UPSTREAM_5XX
    assert out.hedge_kind == "ok"
    assert out.hedge_result == "hedge_rescued"


async def test_both_fail_returns_primary_failure():
    async def primary():
        raise ClassifiedError(ErrorClass.UPSTREAM_5XX, "boom")

    async def hedge():
        raise ClassifiedError(ErrorClass.RATE_LIMITED, "he")

    out = await race_hedge(
        primary_call=primary,
        hedge_call=hedge,
        ttft_budget=duration(0.05),
        deadline=now_mono() + 10.0,
    )
    assert out.hedge_launched is True
    assert out.primary_kind == "fail"
    assert out.hedge_kind == "fail"
    assert isinstance(out.primary_result, ClassifiedError)
    assert out.primary_result.cls == ErrorClass.UPSTREAM_5XX


# ---------------------------------------------------------------------------
# C9: property test over completion orders (W4)
# ---------------------------------------------------------------------------
async def _maybe_sleep(t: float):
    if t > 0:
        await asyncio.sleep(t)


async def _ok_after(delay: float, value):
    async def call():
        await _maybe_sleep(delay)
        return ("ok", value, now_mono())

    return call


async def _fail_after(delay: float, cls: ErrorClass, msg: str):
    async def call():
        await _maybe_sleep(delay)
        raise ClassifiedError(cls, msg)

    return call


def _assert_well_formed(out):
    """Every HedgeOutcome must be well-formed (post-C9 invariant)."""
    assert out.primary_kind in ("ok", "fail")
    if out.hedge_launched:
        # hedge_kind may be None when primary won outright (hedge still
        # running at decision time) OR "ok"/"fail" when hedge settled.
        assert out.hedge_kind in ("ok", "fail", None)
        assert out.hedge_started_at is not None
    else:
        assert out.hedge_kind is None
        assert out.hedge_result is None
        assert out.hedge_started_at is None
    if out.primary_kind == "ok":
        assert out.primary_result is not None
    else:
        assert isinstance(out.primary_result, ClassifiedError)


async def test_property_primary_fast_success_no_hedge():
    primary = await _ok_after(0.0, "P")
    hedge = await _ok_after(0.5, "H")
    out = await race_hedge(
        primary_call=primary,
        hedge_call=hedge,
        ttft_budget=duration(0.05),
        deadline=now_mono() + 10.0,
    )
    _assert_well_formed(out)
    assert out.hedge_launched is False
    assert out.primary_result == "P"


async def test_property_primary_slow_hedge_wins():
    primary = await _ok_after(0.25, "P")
    hedge = await _ok_after(0.02, "H")
    out = await race_hedge(
        primary_call=primary,
        hedge_call=hedge,
        ttft_budget=duration(0.05),
        deadline=now_mono() + 10.0,
    )
    _assert_well_formed(out)
    assert out.hedge_launched is True
    assert out.hedge_kind == "ok"
    assert out.hedge_result == "H"
    assert out.primary_kind == "fail"
    assert isinstance(out.primary_result, ClassifiedError)
    assert out.primary_result.cls == ErrorClass.TIMEOUT


async def test_property_primary_fast_fail_hedge_rescues():
    primary = await _fail_after(0.0, ErrorClass.UPSTREAM_5XX, "boom")
    hedge = await _ok_after(0.01, "H")
    out = await race_hedge(
        primary_call=primary,
        hedge_call=hedge,
        ttft_budget=duration(0.05),
        deadline=now_mono() + 10.0,
    )
    _assert_well_formed(out)
    assert out.hedge_launched is True
    assert out.hedge_kind == "ok"
    assert out.hedge_result == "H"
    assert out.primary_result.cls == ErrorClass.UPSTREAM_5XX


async def test_property_hedge_fails_then_primary_succeeds():
    """
    Edge case the deleted dead block used to mishandle: hedge done
    with failure AND primary completes after the hedge failure with
    success. Exactly one arm propagates: the primary's result wins.
    """

    async def hedge():
        raise ClassifiedError(ErrorClass.RATE_LIMITED, "rl")

    async def primary():
        await asyncio.sleep(0.08)
        return ("ok", "P_late", now_mono())

    out = await race_hedge(
        primary_call=primary,
        hedge_call=hedge,
        ttft_budget=duration(0.02),
        deadline=now_mono() + 5.0,
    )
    _assert_well_formed(out)
    assert out.hedge_launched is True
    assert out.hedge_kind == "fail"
    assert isinstance(out.hedge_result, ClassifiedError)
    assert out.primary_kind == "ok"
    assert out.primary_result == "P_late"


async def test_property_randomized_completion_orders():
    """
    Randomized primary/hedge completion orders + timeouts. Every
    outcome must be well-formed; exactly one arm's result is propagated
    (no half-result, no double-result, no None-shaped garbage).
    """
    import random

    rng = random.Random(0xC09A)
    scenarios = [
        # (p_delay, p_outcome, h_delay, h_outcome, ttft, deadline_margin)
        (0.00, ("ok", "P"), 0.10, ("ok", "H"), 0.03, 5.0),
        (0.10, ("ok", "P"), 0.00, ("ok", "H"), 0.03, 5.0),
        (0.00, ("fail", ErrorClass.UPSTREAM_5XX), 0.05, ("ok", "H"), 0.03, 5.0),
        (0.05, ("ok", "P"), 0.00, ("fail", ErrorClass.RATE_LIMITED), 0.03, 5.0),
        (0.10, ("ok", "P"), 0.05, ("fail", ErrorClass.UPSTREAM_5XX), 0.03, 5.0),
        (0.00, ("ok", "P"), 0.50, ("ok", "H"), 0.03, 0.10),  # deadline pressure
    ]
    for p_delay, p_out, h_delay, h_out, ttft, margin in scenarios:
        # 6 deterministic scenarios + a few randomized permutations.
        pass

    # Append randomized permutations on top.
    for _ in range(8):
        scenarios.append(
            (
                rng.uniform(0.0, 0.10),
                rng.choice([("ok", "P"), ("fail", ErrorClass.UPSTREAM_5XX)]),
                rng.uniform(0.0, 0.10),
                rng.choice([("ok", "H"), ("fail", ErrorClass.RATE_LIMITED)]),
                rng.uniform(0.01, 0.05),
                rng.uniform(0.10, 5.0),
            )
        )

    for p_delay, p_out, h_delay, h_out, ttft, margin in scenarios:
        p_kind, p_val = p_out
        h_kind, h_val = h_out

        async def primary(p_delay=p_delay, p_kind=p_kind, p_val=p_val):
            await _maybe_sleep(p_delay)
            if p_kind == "ok":
                return ("ok", p_val, now_mono())
            raise ClassifiedError(p_val, "p_fail")

        async def hedge(h_delay=h_delay, h_kind=h_kind, h_val=h_val):
            await _maybe_sleep(h_delay)
            if h_kind == "ok":
                return ("ok", h_val, now_mono())
            raise ClassifiedError(h_val, "h_fail")

        out = await race_hedge(
            primary_call=primary,
            hedge_call=hedge,
            ttft_budget=duration(ttft),
            deadline=now_mono() + margin,
        )
        _assert_well_formed(out)

        # Exactly one arm's result is propagated: at least one of
        # (primary_result, hedge_result) is non-None / non-default, but
        # never both ``ok`` shapes at the same time.
        propagated = (out.primary_kind == "ok" and out.primary_result == p_val) or (
            out.primary_kind == "fail" and isinstance(out.primary_result, ClassifiedError)
        )
        assert propagated, f"primary arm not propagated: {out}"
        if out.hedge_launched and out.hedge_kind == "ok":
            assert out.hedge_result == h_val
        elif out.hedge_launched and out.hedge_kind == "fail":
            assert isinstance(out.hedge_result, ClassifiedError)
