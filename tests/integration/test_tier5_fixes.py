"""
Integration tests for Tier 5 architectural fixes (safe subset: T5-B, T5-C).

T5-A (BackgroundLoop thread separation) and T5-D (PROBE priority demotion) are
deferred: T5-A is unsafe as written (background tasks call lifecycle.serve()
into a serving-loop-bound FairSemaphore), and T5-D's admission-layer gate never
fires for internal PROBE traffic. Both require a dedicated design pass first.
"""

import asyncio

import pytest


class TestBackpressure:
    """T5-B: Admission control rejects under saturation."""

    async def test_basic_admit_release(self):
        from edge.middleware.backpressure import BackpressureState

        bp = BackpressureState()
        assert await bp.try_admit() is True
        assert bp.in_flight == 1
        await bp.release()
        assert bp.in_flight == 0

    async def test_rejects_at_capacity(self):
        from edge.middleware.backpressure import BackpressureState

        bp = BackpressureState()
        for _ in range(500):
            assert await bp.try_admit() is True
        # Next request should be rejected
        assert await bp.try_admit() is False
        # Release one slot; admission should succeed again
        await bp.release()
        assert await bp.try_admit() is True

    async def test_release_never_goes_negative(self):
        from edge.middleware.backpressure import BackpressureState

        bp = BackpressureState()
        await bp.release()
        assert bp.in_flight == 0

    def test_utilization_property(self):
        from edge.middleware.backpressure import BackpressureState

        bp = BackpressureState()
        assert bp.utilization == 0.0


class TestSingleFlight:
    """T5-C: Identical in-flight requests are coalesced."""

    async def test_singleflight_deduplicates(self):
        from orchestration.singleflight import SingleFlight

        sf = SingleFlight()
        call_count = 0

        async def _expensive():
            nonlocal call_count
            call_count += 1
            await asyncio.sleep(0.05)
            return "result"

        key = b"test-key"
        results = await asyncio.gather(
            sf.do(key, _expensive),
            sf.do(key, _expensive),
            sf.do(key, _expensive),
        )
        assert results == ["result", "result", "result"]
        assert call_count == 1  # Only one execution
        assert sf.stats()["hits"] == 2

    async def test_singleflight_distinct_keys_execute_separately(self):
        from orchestration.singleflight import SingleFlight

        sf = SingleFlight()
        call_count = 0

        async def _expensive():
            nonlocal call_count
            call_count += 1
            await asyncio.sleep(0.05)
            return call_count

        await asyncio.gather(
            sf.do(b"k1", _expensive),
            sf.do(b"k2", _expensive),
        )
        assert call_count == 2

    async def test_singleflight_propagates_errors(self):
        from orchestration.singleflight import SingleFlight

        sf = SingleFlight()

        async def _failing():
            raise ValueError("boom")

        with pytest.raises(ValueError, match="boom"):
            await sf.do(b"error-key", _failing)

        # Key should be cleaned up so later calls execute fresh
        assert b"error-key" not in sf._in_flight
        assert sf.stats()["errors"] == 1

    async def test_leader_cancelled_waiters_raise_immediately(self):
        """P8/B1: CancelledError is a BaseException; a cancelled leader must
        cancel every coalesced waiter instead of leaving their futures
        unresolved (which hung until the request deadline)."""
        from orchestration.singleflight import SingleFlight

        sf = SingleFlight()
        release = asyncio.Event()

        async def _leader():
            await release.wait()
            return "late"

        leader = asyncio.ensure_future(sf.do(b"cancel-key", _leader))
        await asyncio.sleep(0)  # let the leader register the future

        waiter_results: list[object] = []

        async def _waiter() -> None:
            try:
                result = await asyncio.wait_for(sf.do(b"cancel-key", _leader), timeout=1.0)
                waiter_results.append(("ok", result))
            except asyncio.CancelledError:
                waiter_results.append(("cancelled",))
            except asyncio.TimeoutError:
                waiter_results.append(("timeout",))  # the old bug: hung forever

        async def _canceller() -> None:
            # Cancel the leader while the waiters are registered on its future.
            await asyncio.sleep(0.05)
            leader.cancel()

        await asyncio.gather(_waiter(), _waiter(), _waiter(), _canceller())
        with pytest.raises(asyncio.CancelledError):
            await leader

        assert len(waiter_results) == 3
        assert all(r == ("cancelled",) for r in waiter_results), waiter_results

    async def test_leader_baseexception_propagates(self):
        """P8/B1: KeyboardInterrupt/SystemExit from the leader must reach
        waiters; the key must be cleaned up so the next call executes fresh."""
        from orchestration.singleflight import SingleFlight

        sf = SingleFlight()

        async def _dying():
            raise KeyboardInterrupt

        waiter_exc: list[BaseException | None] = [None]

        async def _waiter() -> None:
            try:
                await asyncio.wait_for(sf.do(b"die-key", _dying), timeout=0.5)
            except BaseException as exc:
                waiter_exc[0] = exc

        await _waiter()
        assert isinstance(waiter_exc[0], KeyboardInterrupt)
        assert b"die-key" not in sf._in_flight

        # Fresh execution afterwards: key was released.
        async def _fine() -> str:
            return "recovered"

        assert await sf.do(b"die-key", _fine) == "recovered"

    async def test_waiter_cancellation_does_not_disturb_others(self):
        """P8/B1: one waiter timing out/cancelling must not affect the rest."""
        from orchestration.singleflight import SingleFlight

        sf = SingleFlight()

        async def _slow():
            await asyncio.sleep(0.05)
            return "shared"

        loser = asyncio.ensure_future(sf.do(b"mix-key", _slow))
        loser.cancel()  # waiter cancelled while awaiting the shared future
        with pytest.raises(asyncio.CancelledError):
            await loser

        assert await asyncio.wait_for(sf.do(b"mix-key", _slow), timeout=0.5) == "shared"
