"""
Wave 1.3 (H10 + C7) — grant-unwind tests.

H10: ``BudgetService.lease()`` must unwind the rate grant if the downstream
sem.acquire() fails (timeout or cancellation) or if the revalidation path
discards the lease. Otherwise the rate limiter leaks bucket tokens and
window reservations (phantom usage / over-throttling).

C7: the refund path must clamp tokens to ``bucket.burst`` to avoid
surplus-discard-then-overfill on rapid grant/refund cycles.
"""

from __future__ import annotations

import asyncio

import pytest

from kernel.clock import deadline_in, duration, now_mono
from kernel.errors import ClassifiedError, ErrorClass
from kernel.identity import ProviderName
from state.budgets import BudgetService
from state.circuits import InMemoryCircuitRegistry
from state.keys import InMemoryKeyVault, ProviderKeyConfig
from state.rates import InMemoryRateLimiter, ProviderLimits, ProviderRateConfig

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _make_limiter(rpm: int | None = None, rate: float = 1.0, burst: int = 5) -> InMemoryRateLimiter:
    return InMemoryRateLimiter(
        {
            ProviderName("Prov"): ProviderRateConfig(
                provider=ProviderName("Prov"),
                rate_per_sec=rate,
                burst=burst,
                limits=ProviderLimits(rpm=rpm) if rpm else ProviderLimits(),
            ),
        }
    )


def _make_budgets(
    *,
    limiter: InMemoryRateLimiter | None = None,
    public: bool = True,
    concurrency_limit: int | None = 1,
) -> BudgetService:
    keys = InMemoryKeyVault(
        {
            ProviderName("Prov"): ProviderKeyConfig(
                provider=ProviderName("Prov"),
                api_keys=() if public else ("k1", "k2"),
                public=public,
            ),
        }
    )
    rates = limiter or _make_limiter()
    circuits = InMemoryCircuitRegistry()
    budgets = BudgetService(keys, rates, circuits)
    budgets.register_provider(
        ProviderName("Prov"),
        public=public,
        concurrency_limit=concurrency_limit,
    )
    return budgets


def _bucket(limiter: InMemoryRateLimiter) -> object:
    return limiter._buckets["Prov"]


def _tracker(limiter: InMemoryRateLimiter) -> object:
    return limiter._trackers[("Prov", None, None)]


# ---------------------------------------------------------------------------
# 1. Semaphore held + short deadline → lease raises; bucket + window restored.
# ---------------------------------------------------------------------------


async def test_lease_timeout_unwinds_full_path():
    """H10: full bucket path. Holding the sem and using a short deadline
    forces the lease to time out. The rate grant (token + window reservation)
    must be unwound so the limiter ends in the same state it started."""
    limiter = _make_limiter(rpm=100, rate=1.0, burst=10)  # slow rate
    budgets = _make_budgets(limiter=limiter, concurrency_limit=1)

    bucket = _bucket(limiter)
    tracker = _tracker(limiter)

    # Hold the only semaphore slot.
    sem = budgets._semaphores[ProviderName("Prov")]
    await sem.acquire(deadline=None)

    tokens_before = bucket.tokens
    req_min_before = len(tracker.req_min)

    deadline = deadline_in(duration(0.05))  # 50 ms — semaphore cannot free in time
    with pytest.raises(ClassifiedError) as exc_info:
        async with budgets.lease(ProviderName("Prov"), deadline):
            pass
    assert exc_info.value.cls == ErrorClass.TIMEOUT

    # Window reservation must be rolled back (the H10 fix).
    assert len(tracker.req_min) == req_min_before
    # Bucket must not be in deficit (the H10 fix); refill-apply during unwind
    # only adds tokens, so the post-unwind balance is >= pre-attempt.
    assert bucket.tokens >= tokens_before
    # Specifically: the field's "balance at last_refill" interpretation
    # (F + (now - last_refill)*r, capped at burst) must be >= pre-attempt
    # balance, modulo elapsed-time refill. The grant that was leaked pre-fix
    # would have left tokens exactly 1.0 BELOW pre-attempt (the full-path
    # leak), so we assert the refund +1.0 was applied by checking that
    # (tokens_after - tokens_before) is NOT exactly -1.0 (modulo a small
    # refill-positive drift).
    delta = bucket.tokens - tokens_before
    assert delta > -1.0 + 1e-6, f"bucket drained by {delta} — grant was not unwound"


# ---------------------------------------------------------------------------
# 2. Deficit bucket path. Same outcome, different starting state.
# ---------------------------------------------------------------------------


async def test_lease_timeout_unwinds_deficit_path():
    """H10: deficit bucket path. Bucket starts with < 1 token, so _take_token
    must sleep until a token is available. After unwind, the limiter must
    not be left with a phantom -1 reservation."""
    # Slow rate (1.0/s) and tight deadline so refill accrual during the
    # test stays small and predictable.
    limiter = _make_limiter(rpm=100, rate=1.0, burst=10)
    budgets = _make_budgets(limiter=limiter, concurrency_limit=1)

    bucket = _bucket(limiter)

    # Manually refill to a known small value so the next acquire is deficit.
    async with bucket.lock:
        bucket.tokens = 0.3
        bucket.last_refill = float(now_mono())

    sem = budgets._semaphores[ProviderName("Prov")]
    await sem.acquire(deadline=None)

    tracker = _tracker(limiter)
    req_min_before = len(tracker.req_min)

    # Rate-acquire sleeps (1-0.3)/1.0 = 0.7 s; deadline 1.0 s is enough.
    # Sem held → sem.acquire(deadline=1.0) raises TimeoutError in 1 s.
    deadline = deadline_in(duration(1.0))
    with pytest.raises(ClassifiedError) as exc_info:
        async with budgets.lease(ProviderName("Prov"), deadline):
            pass
    assert exc_info.value.cls == ErrorClass.TIMEOUT

    # Window count unchanged.
    assert len(tracker.req_min) == req_min_before

    # Deficit path correctness. Pre-fix: after the deficit wait,
    # bucket.tokens = 0.0 (the +1.0 refund never happened). Post-fix: the
    # unwind applies +1.0 (clamped to burst), so bucket.tokens is in
    # (0.99, 1.01) at the moment of unwind (plus a small refill drift
    # proportional to rate * (test_time - unwind_time)). The +1.0 refund
    # is the critical signal — pre-fix would leave this near 0.0.
    # We assert the *minimum* expected: at least 0.95 (the refund minus
    # any tiny noise; 0.3 + 0.7s of refill at rate=1.0 ≈ 1.0 at moment
    # of token availability, +1.0 refund = 2.0 immediately post-unwind
    # — but bounded by burst=10).
    assert bucket.tokens >= 0.95, (
        f"deficit-path bucket.tokens = {bucket.tokens} — refund not applied "
        f"(pre-fix would leave this near 0.0)"
    )

    sem.release()


# ---------------------------------------------------------------------------
# 3. Cancel a task blocked in the window sleep. Reservation rolled back.
# ---------------------------------------------------------------------------


async def test_cancel_in_window_sleep_unwinds():
    """H10: cancellation inside the rate acquire's window-sleep self-unwinds.

    The grant object exists before the sleep, so the try/except around
    the sleep in rates.acquire() must call grant.unwind() and re-raise
    before the budgets layer even sees the failure."""
    # rpm=1 forces the second acquire to wait ~60s on the window.
    limiter = _make_limiter(rpm=1)
    bucket = _bucket(limiter)
    tracker = _tracker(limiter)

    # Consume the single rpm slot.
    await limiter.acquire(ProviderName("Prov"), deadline_in(duration(5.0)))

    req_min_before = len(tracker.req_min)  # == 1
    tokens_before = bucket.tokens

    # Second acquire will be parked in await asyncio.sleep(wait_s).
    # Use a long enough deadline that the rate acquire doesn't time out
    # (wait_s = 60s; we cancel before that anyway).
    task = asyncio.create_task(limiter.acquire(ProviderName("Prov"), deadline_in(duration(120.0))))
    # Yield repeatedly so the coroutine reaches the sleep.
    for _ in range(20):
        await asyncio.sleep(0.05)
        if len(tracker.req_min) == req_min_before + 1:
            break
    # Confirm the reservation was recorded (sync block before the sleep).
    assert len(tracker.req_min) == req_min_before + 1

    # Cancel mid-sleep.
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Reservation must be rolled back.
    assert len(tracker.req_min) == req_min_before
    # Token refunded (the deficit-path refund +1.0, clamped to burst).
    assert bucket.tokens >= tokens_before


# ---------------------------------------------------------------------------
# 4. Unwind is idempotent.
# ---------------------------------------------------------------------------


async def test_unwind_idempotent():
    """H10: double-unwind must not double-refund."""
    limiter = _make_limiter(rpm=100)
    bucket = _bucket(limiter)
    tracker = _tracker(limiter)

    grant = await limiter.acquire(ProviderName("Prov"), deadline_in(duration(5.0)))
    tokens_after_take = bucket.tokens
    req_min_after_take = len(tracker.req_min)

    await grant.unwind()
    tokens_after_one = bucket.tokens
    req_min_after_one = len(tracker.req_min)

    # Second unwind must be a no-op.
    await grant.unwind()
    assert bucket.tokens == tokens_after_one
    assert len(tracker.req_min) == req_min_after_one

    # And the unwind applied exactly one refund (not zero, not two).
    assert tokens_after_one - tokens_after_take == pytest.approx(1.0, abs=1e-3)
    assert req_min_after_one == req_min_after_take - 1


# ---------------------------------------------------------------------------
# 5. Burst clamp on unwind.
# ---------------------------------------------------------------------------


async def test_burst_clamp_on_unwind():
    """C7: refunding a +1.0 token into a bucket already at burst must clamp
    to burst, not push to burst+1 (which would inflate headroom past 1.0)."""
    limiter = _make_limiter(rpm=100)
    bucket = _bucket(limiter)

    # Pin the bucket to exactly burst tokens.
    async with bucket.lock:
        bucket.tokens = bucket.burst  # 50
        bucket.last_refill = float(now_mono())

    grant = await limiter.acquire(ProviderName("Prov"), deadline_in(duration(5.0)))
    # After acquire, tokens = 49 (50 - 1).
    assert bucket.tokens == pytest.approx(bucket.burst - 1.0, abs=1e-6)

    await grant.unwind()
    # Refund +1.0, but bucket is at burst already → clamp to burst.
    assert bucket.tokens == pytest.approx(bucket.burst, abs=1e-6)
    assert bucket.tokens <= bucket.burst
