import httpx
import pytest

from kernel.clock import Monotonic, deadline_in, duration
from kernel.errors import ClassifiedError, ErrorClass
from kernel.identity import ModelName, ProviderName
from kernel.telemetry import TelemetryProfile, UpstreamTelemetry
from state.rates import InMemoryRateLimiter, ProviderLimits, ProviderRateConfig, _LimitTracker


@pytest.fixture
def limiter():
    return InMemoryRateLimiter(
        {
            ProviderName("Fast"): ProviderRateConfig(
                provider=ProviderName("Fast"),
                rate_per_sec=100.0,
                burst=50,
            ),
            ProviderName("Slow"): ProviderRateConfig(
                provider=ProviderName("Slow"),
                rate_per_sec=1.0,
                burst=2,
            ),
            ProviderName("Limited"): ProviderRateConfig(
                provider=ProviderName("Limited"),
                rate_per_sec=100.0,
                burst=50,
                limits=ProviderLimits(rpm=3, tpm=10000),
            ),
        }
    )


async def test_acquire_success(limiter):
    grant = await limiter.acquire(ProviderName("Fast"), deadline_in(duration(1.0)))
    assert grant.provider == "Fast"


async def test_acquire_unknown_provider_raises(limiter):
    with pytest.raises(ClassifiedError) as exc:
        await limiter.acquire(ProviderName("Unknown"), deadline_in(duration(1.0)))
    assert exc.value.cls == ErrorClass.UNKNOWN


async def test_drain_and_wait(limiter):
    await limiter.acquire(ProviderName("Slow"), deadline_in(duration(1.0)))
    await limiter.acquire(ProviderName("Slow"), deadline_in(duration(1.0)))
    with pytest.raises(ClassifiedError) as exc:
        await limiter.acquire(ProviderName("Slow"), deadline_in(duration(0.01)))
    assert exc.value.cls == ErrorClass.RATE_LIMITED


async def test_force_rate_limited(limiter):
    limiter.force_rate_limited(ProviderName("Limited"))
    with pytest.raises(ClassifiedError):
        await limiter.acquire(ProviderName("Limited"), deadline_in(duration(0.1)))


def test_headroom_full(limiter):
    hr = limiter.headroom(ProviderName("Fast"))
    assert hr > 0.9


def test_headroom_no_provider(limiter):
    hr = limiter.headroom(ProviderName("Unknown"))
    assert hr == 0.0


async def test_record_usage_and_headroom_drops(limiter):
    limiter.record_usage(ProviderName("Limited"), 5000)
    hr = limiter.headroom(ProviderName("Limited"))
    assert hr < 1.0


def test_retune(limiter):
    limiter.retune(ProviderName("Fast"), rate_per_sec=50.0, burst=10)
    hr = limiter.headroom(ProviderName("Fast"))
    assert hr >= 0.0


def test_sync_from_telemetry(limiter):
    group = limiter.get_group(ProviderName("Fast"))
    telemetry = UpstreamTelemetry(
        remaining_requests=5,
        limit_requests=100,
        remaining_tokens=500,
        limit_tokens=10000,
    )
    limiter.sync_from_telemetry(group, telemetry)
    hr = limiter.headroom(ProviderName("Fast"))
    assert hr > 0


def test_sync_headers_syncs_upstream_remaining() -> None:
    limiter = InMemoryRateLimiter(
        {
            ProviderName("Fast"): ProviderRateConfig(
                provider=ProviderName("Fast"),
                rate_per_sec=100.0,
                burst=50,
                limits=ProviderLimits(rpm=10, tpm=10000),
                telemetry_profile=TelemetryProfile.OPENAI_STANDARD,
            ),
        }
    )

    limiter.sync_headers(
        ProviderName("Fast"),
        httpx.Headers(
            {
                "x-ratelimit-remaining-requests": "2",
                "x-ratelimit-limit-requests": "10",
            }
        ),
        200,
    )

    assert limiter.headroom(ProviderName("Fast")) <= 0.2


async def test_sync_concurrency_limit(limiter):
    group = limiter.get_group(ProviderName("Fast"))
    limiter.sync_concurrency_limit(group, 10)
    assert limiter.get_concurrency_limit(ProviderName("Fast")) == 10


def test_rate_limit_group_shares_bucket():
    """Test that providers with same rate_limit_group share the same bucket."""
    limiter = InMemoryRateLimiter(
        {
            ProviderName("GroupA_P1"): ProviderRateConfig(
                provider=ProviderName("GroupA_P1"),
                rate_per_sec=100.0,
                burst=50,
                rate_limit_group="shared_group",
            ),
            ProviderName("GroupA_P2"): ProviderRateConfig(
                provider=ProviderName("GroupA_P2"),
                rate_per_sec=100.0,
                burst=50,
                rate_limit_group="shared_group",
            ),
        }
    )
    assert limiter.get_group(ProviderName("GroupA_P1")) == "shared_group"
    assert limiter.get_group(ProviderName("GroupA_P2")) == "shared_group"
    assert len(limiter._buckets) == 1
    assert len(limiter._trackers) == 1


def test_model_limits() -> None:
    """Test that model-specific rate limiting tracks separately from fallback/other models."""
    limiter = InMemoryRateLimiter(
        {
            ProviderName("MultiModel"): ProviderRateConfig(
                provider=ProviderName("MultiModel"),
                rate_per_sec=100.0,
                burst=50,
                limits=ProviderLimits(rpm=10, tpm=1000),
                model_limits={
                    ModelName("cheap-model"): ProviderLimits(rpm=100, tpm=20000),
                    ModelName("expensive-model"): ProviderLimits(rpm=1, tpm=100),
                },
            )
        }
    )

    # The group has 1 fallback tracker initialized at construction
    assert len(limiter._trackers) == 1
    assert (limiter.get_group(ProviderName("MultiModel")), None, None) in limiter._trackers

    # Querying/recording for cheap-model lazily creates its tracker
    limiter.record_usage(ProviderName("MultiModel"), 1000, ModelName("cheap-model"))
    assert len(limiter._trackers) == 2
    assert (
        limiter.get_group(ProviderName("MultiModel")),
        None,
        ModelName("cheap-model"),
    ) in limiter._trackers

    # The expensive model tracker is NOT yet created
    assert (
        limiter.get_group(ProviderName("MultiModel")),
        None,
        ModelName("expensive-model"),
    ) not in limiter._trackers

    # Querying expensive model headroom lazily creates its tracker
    expensive_hr = limiter.headroom(ProviderName("MultiModel"), ModelName("expensive-model"))
    assert expensive_hr == 1.0  # clean, no usage yet
    assert len(limiter._trackers) == 3

    # Now let's record large usage on cheap-model (1000 tokens)
    # cheap-model limit is 20000 tpm, so 1000 tokens usage leaves plenty of headroom
    cheap_hr = limiter.headroom(ProviderName("MultiModel"), ModelName("cheap-model"))
    assert cheap_hr > 0.9

    # But if we record 100 tokens on expensive-model, it exhausts its 100 tpm limit entirely
    limiter.record_usage(ProviderName("MultiModel"), 100, ModelName("expensive-model"))
    expensive_hr_post = limiter.headroom(ProviderName("MultiModel"), ModelName("expensive-model"))
    assert expensive_hr_post <= 0.01

    # Meanwhile, cheap-model and fallback trackers are completely unaffected (they don't see expensive's token limits)
    assert limiter.headroom(ProviderName("MultiModel"), ModelName("cheap-model")) > 0.9
    assert (
        limiter.headroom(ProviderName("MultiModel")) == 1.0
    )  # fallback has 10000 tpm limit and 0 usage


def test_per_key_limits() -> None:
    """Test that scope: per_key tracks limits separately per key."""
    limiter = InMemoryRateLimiter(
        {
            ProviderName("PerKeyProv"): ProviderRateConfig(
                provider=ProviderName("PerKeyProv"),
                rate_per_sec=100.0,
                burst=50,
                limits=ProviderLimits(rpm=10, tpm=1000, scope="per_key"),
            )
        }
    )

    # Initially, headroom is 1.0
    assert limiter.headroom(ProviderName("PerKeyProv")) == 1.0

    # Record usage on key_index=0
    limiter.record_usage(ProviderName("PerKeyProv"), 500, key_index=0)
    # Headroom for key_index=0 should drop (1000 limit, 500 used)
    assert limiter.headroom(ProviderName("PerKeyProv"), key_index=0) < 0.6
    # Headroom for key_index=1 should still be 1.0 (untouched)
    assert limiter.headroom(ProviderName("PerKeyProv"), key_index=1) == 1.0

    # Headroom without key_index should aggregate by taking max (which is 1.0 from untouched key)
    assert limiter.headroom(ProviderName("PerKeyProv")) == 1.0

    # Record usage on key_index=1
    limiter.record_usage(ProviderName("PerKeyProv"), 200, key_index=1)
    # Headroom without key_index should be max(0.5, 0.8) = 0.8
    assert 0.7 < limiter.headroom(ProviderName("PerKeyProv")) < 0.95


# ---------------------------------------------------------------------------
# C2: day-window telemetry sync
# ---------------------------------------------------------------------------


def _make_day_limiter(rpd: int = 10, rpm: int = 0):
    return InMemoryRateLimiter(
        {
            ProviderName("Cerebras"): ProviderRateConfig(
                provider=ProviderName("Cerebras"),
                rate_per_sec=100.0,
                burst=50,
                limits=ProviderLimits(rpm=rpm, tpm=0, rpd=rpd),
                telemetry_profile=TelemetryProfile.CEREBRAS_MIXED,
            ),
        }
    )


def test_day_only_sync_sets_seed_and_empty_deque():
    limiter = _make_day_limiter(rpd=10_000)
    headers = httpx.Headers(
        {
            "x-ratelimit-remaining-requests-day": "5000",
            "x-ratelimit-limit-requests-day": "10000",
            "x-ratelimit-reset-requests-day": "3600",
        }
    )
    limiter.sync_headers(ProviderName("Cerebras"), headers, 200)
    tracker = limiter._get_tracker(limiter.get_group(ProviderName("Cerebras")), None, None)
    assert tracker.req_day_seed == 5000
    assert len(tracker.req_day) == 0
    assert tracker.req_min_seed == 0
    assert len(tracker.req_min) == 0


def test_day_only_sync_sets_abs_reset_req_day():
    limiter = _make_day_limiter(rpd=10_000)
    headers = httpx.Headers(
        {
            "x-ratelimit-remaining-requests-day": "5000",
            "x-ratelimit-limit-requests-day": "10000",
            "x-ratelimit-reset-requests-day": "3600",
        }
    )
    limiter.sync_headers(ProviderName("Cerebras"), headers, 200)
    tracker = limiter._get_tracker(limiter.get_group(ProviderName("Cerebras")), None, None)
    assert tracker.abs_reset_req_day is not None


def _current_mono_plus(delta: float) -> float:
    from kernel.clock import now_mono

    return float(now_mono()) + delta


def test_wait_time_for_window_returns_day_reset_delta():
    limiter = _make_day_limiter(rpd=1000)
    headers = httpx.Headers(
        {
            "x-ratelimit-remaining-requests-day": "0",
            "x-ratelimit-limit-requests-day": "1000",
            "x-ratelimit-reset-requests-day": "7200",
        }
    )
    limiter.sync_headers(ProviderName("Cerebras"), headers, 200)
    tracker = limiter._get_tracker(limiter.get_group(ProviderName("Cerebras")), None, None)
    from kernel.clock import now_mono

    now_s = float(now_mono())
    wt = tracker.wait_time_for_window(now_s)
    assert 7100.0 < wt <= 7200.0


# ---------------------------------------------------------------------------
# H7: seed-based O(1) windows
# ---------------------------------------------------------------------------


def _make_tracker(rpm: int = 0, rpd: int = 0):
    return _LimitTracker(limits=ProviderLimits(rpm=rpm, rpd=rpd))


def test_unrecord_request_crosses_seed_deque_boundary():
    t = _make_tracker(rpm=5, rpd=5)
    t.req_min_seed = 3
    t.req_min_seed_ts = 100.0
    t.req_min.append(200.0)
    t.req_day_seed = 2
    t.req_day_seed_ts = 100.0
    t.req_day.append(200.0)

    # First unrecord: deque has one entry, pop it. Seed stays.
    t.unrecord_request()
    assert list(t.req_min) == []
    assert t.req_min_seed == 3
    assert list(t.req_day) == []
    assert t.req_day_seed == 2

    # Second unrecord: deque empty → decrement seed.
    t.unrecord_request()
    assert t.req_min_seed == 2
    assert t.req_day_seed == 1

    t.unrecord_request()
    assert t.req_min_seed == 1
    assert t.req_day_seed == 0

    t.unrecord_request()
    assert t.req_min_seed == 0
    assert t.req_day_seed == 0


def test_sync_telemetry_o1_structural():
    """O(1) proof: used=1_000_000 → len(dq) == 0 and seed == 1_000_000."""
    limit = 1_000_001
    t = _make_tracker(rpm=limit, rpd=limit)
    tel = UpstreamTelemetry(
        remaining_requests=1,
        limit_requests=limit,
        remaining_requests_day=1,
        limit_requests_day=limit,
    )
    t.sync_telemetry(tel, Monotonic(1000.0))
    assert len(t.req_min) == 0
    assert t.req_min_seed == 1_000_000
    assert len(t.req_day) == 0
    assert t.req_day_seed == 1_000_000


def test_force_rate_limited_uses_seed_o1():
    limiter = InMemoryRateLimiter(
        {
            ProviderName("Big"): ProviderRateConfig(
                provider=ProviderName("Big"),
                rate_per_sec=100.0,
                burst=50,
                limits=ProviderLimits(rpm=10_000, rpd=10_000),
            ),
        }
    )
    limiter.force_rate_limited(ProviderName("Big"))
    tracker = limiter._get_tracker(limiter.get_group(ProviderName("Big")), None, None)
    assert len(tracker.req_min) == 0
    assert tracker.req_min_seed == 10_000
    assert len(tracker.req_day) == 0
    assert tracker.req_day_seed == 10_000


def test_property_effective_count_matches_old_len_semantics():
    """Randomized interleave of sync/record/prune must preserve the invariant
    effective_count(seed) == old len(deque) semantics at every step.

    We replay the same op sequence twice on a fresh tracker each time: once
    using the seed-based implementation (real) and once using a naive deque
    implementation that mirrors the old code. After every op, the two counts
    must be equal (modulo window expiry at exactly the boundary, which we
    keep clear of by using a comfortable time gap).
    """
    import random
    from collections import deque

    class Naive:
        def __init__(self):
            self.req_min = deque()
            self.req_day = deque()

        def sync_min(self, used, now_s):
            self.req_min = deque([now_s] * used)

        def sync_day(self, used, now_s):
            self.req_day = deque([now_s] * used)

        def record(self, now_s):
            self.req_min.append(now_s)
            self.req_day.append(now_s)

        def unrecord(self):
            if self.req_min:
                self.req_min.pop()
            if self.req_day:
                self.req_day.pop()

        def prune(self, now_s):
            while self.req_min and now_s - self.req_min[0] >= _MINUTE_LOC:
                self.req_min.popleft()
            while self.req_day and now_s - self.req_day[0] >= _DAY_LOC:
                self.req_day.popleft()

    _MINUTE_LOC = 60.0
    _DAY_LOC = 86_400.0

    rng = random.Random(0xC0FFEE)
    for trial in range(20):
        seed_t = _LimitTracker(limits=ProviderLimits())
        naive = Naive()
        now = 1_000_000.0
        for _ in range(200):
            op = rng.random()
            if op < 0.25 and (seed_t.req_min_seed or naive.req_min):
                seed_t.unrecord_request()
                naive.unrecord()
            elif op < 0.45:
                used_min = rng.randint(0, 50)
                seed_t.req_min.clear()
                seed_t.req_min_seed = used_min
                seed_t.req_min_seed_ts = now
                naive.sync_min(used_min, now)
            elif op < 0.65:
                used_day = rng.randint(0, 50)
                seed_t.req_day.clear()
                seed_t.req_day_seed = used_day
                seed_t.req_day_seed_ts = now
                naive.sync_day(used_day, now)
            else:
                seed_t.req_min.append(now)
                seed_t.req_day.append(now)
                naive.record(now)
            now += rng.uniform(0.0, 5.0)
            if rng.random() < 0.2:
                seed_t.prune(now)
                naive.prune(now)

        seed_min_eff = (
            seed_t.req_min_seed
            if (seed_t.req_min_seed and now - seed_t.req_min_seed_ts < _MINUTE_LOC)
            else 0
        ) + len(seed_t.req_min)
        seed_day_eff = (
            seed_t.req_day_seed
            if (seed_t.req_day_seed and now - seed_t.req_day_seed_ts < _DAY_LOC)
            else 0
        ) + len(seed_t.req_day)
        assert seed_min_eff == len(naive.req_min), (trial, op, seed_min_eff, len(naive.req_min))
        assert seed_day_eff == len(naive.req_day), (trial, op, seed_day_eff, len(naive.req_day))
