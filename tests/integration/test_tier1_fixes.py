# tests/integration/test_tier1_fixes.py
"""
Integration tests for all six Tier 1 fixes.
Run: pytest tests/integration/test_tier1_fixes.py -v
"""

import asyncio

import pytest

from kernel.clock import deadline_in, duration, now_mono
from kernel.errors import ClassifiedError, ErrorClass
from kernel.identity import (
    ProviderName,
    RouteKey,
    TenantId,
)
from kernel.types import (
    Content,
    NormalizedResponse,
)

# =============================================================================
# T1-A: RateLimiter TOCTOU
# =============================================================================


class TestRateLimiterTOCTOU:
    """Verify reserve-before-sleep eliminates the TOCTOU race."""

    @pytest.fixture
    def rate_limiter(self):
        from state.rates import InMemoryRateLimiter, ProviderLimits, ProviderRateConfig

        limits = ProviderLimits(rpm=5)
        cfg = {
            ProviderName("test"): ProviderRateConfig(
                provider=ProviderName("test"),
                rate_per_sec=100.0,
                burst=100,
                limits=limits,
            )
        }
        return InMemoryRateLimiter(cfg)

    async def test_concurrent_acquire_respects_rpm_limit(self, rate_limiter):
        """N coroutines acquiring with RPM=5 must produce exactly 5 grants."""
        deadline = deadline_in(duration(10.0))
        results = await asyncio.gather(
            *[rate_limiter.acquire(ProviderName("test"), deadline) for _ in range(10)],
            return_exceptions=True,
        )
        successes = [r for r in results if not isinstance(r, Exception)]
        failures = [r for r in results if isinstance(r, Exception)]
        assert len(successes) == 5
        assert len(failures) == 5
        assert all(
            isinstance(f, ClassifiedError) and f.cls == ErrorClass.RATE_LIMITED for f in failures
        )

    async def test_record_before_sleep_window_accounting(self, rate_limiter):
        """After acquire, the window deque length equals grants issued."""
        deadline = deadline_in(duration(10.0))
        for _ in range(3):
            await rate_limiter.acquire(ProviderName("test"), deadline)
        tracker = rate_limiter._get_tracker("test", None, None)
        assert len(tracker.req_min) == 3


# =============================================================================
# T1-B: BudgetService Key Revalidation
# =============================================================================


class TestBudgetKeyRevalidation:
    """Verify key revalidation after rate/sem acquisition."""

    async def test_lease_raises_after_max_retries(self):
        """If all keys keep dying during acquisition, lease raises."""
        from state.budgets import BudgetService
        from state.circuits import InMemoryCircuitRegistry
        from state.keys import InMemoryKeyVault, KeyState, ProviderKeyConfig
        from state.rates import InMemoryRateLimiter, ProviderLimits, ProviderRateConfig

        key_cfg = {
            ProviderName("test"): ProviderKeyConfig(
                provider=ProviderName("test"),
                api_keys=("key1", "key2"),
            )
        }
        keys = InMemoryKeyVault(key_cfg)
        # Force all keys to DEAD
        for k in keys._providers[ProviderName("test")]:
            k.state = KeyState.DEAD
            k.state_until = 0.0

        rate_cfg = {
            ProviderName("test"): ProviderRateConfig(
                provider=ProviderName("test"),
                rate_per_sec=100.0,
                burst=100,
                limits=ProviderLimits(),
            )
        }
        rates = InMemoryRateLimiter(rate_cfg)
        circuits = InMemoryCircuitRegistry()
        budgets = BudgetService(keys, rates, circuits)
        budgets.register_provider(ProviderName("test"), public=False)

        deadline = deadline_in(duration(5.0))
        with pytest.raises(ClassifiedError) as exc_info:
            async with budgets.lease(ProviderName("test"), deadline):
                pass
        assert exc_info.value.cls == ErrorClass.AUTH_EXHAUSTED


# =============================================================================
# T1-C: Cache min_iq Quality Floor
# =============================================================================


class TestCacheQualityFloor:
    """Verify cache respects tenant min_iq quality floor."""

    @pytest.fixture
    def cache(self, tmp_path):
        from state.cache import QualityAwareCache

        return QualityAwareCache(cache_dir=tmp_path, ttl_s=3600.0)

    async def test_cache_hit_respects_min_iq(self, cache):
        """A response served at IQ 50 must not satisfy a min_iq=70 request."""
        import time

        from kernel.clock import WallTime
        from kernel.types import TextPart
        from state.cache import _CacheEntry, _CacheKey

        await cache.open()

        # Build a cache entry served at IQ 50
        resp = NormalizedResponse(
            content=Content(parts=(TextPart(text="test response"),)),
            finish_reason="stop",
            prompt_tokens=10,
            completion_tokens=20,
            served_route=RouteKey("test/model"),
            served_at=WallTime(time.time()),
            latency_s=0.5,
            cost_usd=0.001,
        )
        key = _CacheKey(
            tenant=TenantId("default"),
            content_hash=b"test_hash",
            response_format_tag="text",
            schema_hash=None,
            sampling_signature=b"sig",
            workload_tag="chat",
        )
        entry = _CacheEntry(
            response=resp,
            served_route=RouteKey("test/model"),
            served_iq=50,
            cached_at=time.time(),
        )
        # Manually insert into hot cache
        k = key.to_bytes()
        cache._hot[k] = entry

        # Request with min_iq=0 should hit
        result = await cache.get(key, min_iq=0)
        assert result is not None

        # Request with min_iq=70 should miss (served_iq=50 < 70)
        result = await cache.get(key, min_iq=70)
        assert result is None

        # Request with min_iq=50 should hit (served_iq=50 >= 50)
        result = await cache.get(key, min_iq=50)
        assert result is not None

        await cache.close()

    async def test_public_put_records_served_iq_round_trip(self, cache):
        """Public put(key, resp, served_iq=50) is gated at read time per min_iq."""
        import time

        from kernel.clock import WallTime
        from kernel.types import TextPart
        from state.cache import _CacheKey

        await cache.open()

        resp = NormalizedResponse(
            content=Content(parts=(TextPart(text="round-trip response body"),)),
            finish_reason="stop",
            prompt_tokens=10,
            completion_tokens=20,
            served_route=RouteKey("test/model"),
            served_at=WallTime(time.time()),
            latency_s=0.5,
            cost_usd=0.001,
        )
        key = _CacheKey(
            tenant=TenantId("default"),
            content_hash=b"rt_hash",
            response_format_tag="text",
            schema_hash=None,
            sampling_signature=b"rt_sig",
            workload_tag="chat",
        )

        # Write through the public API: served_iq=50 must be recorded in the entry.
        await cache.put(key, resp, served_iq=50)

        # min_iq=70 > served_iq=50 -> MISS (the floor is honored at read time).
        result = await cache.get(key, min_iq=70)
        assert result is None

        # min_iq=50 == served_iq=50 -> HIT.
        result = await cache.get(key, min_iq=50)
        assert result is not None
        assert result.served_iq == 50

        # min_iq=0 -> HIT (no floor).
        result = await cache.get(key, min_iq=0)
        assert result is not None

        await cache.close()

    async def test_disk_tier_preserves_served_iq(self, tmp_path):
        """Serialize/deserialize through the disk path must preserve served_iq."""
        import time

        from kernel.clock import WallTime
        from kernel.types import TextPart
        from state.cache import (
            QualityAwareCache,
            _CacheEntry,
            _CacheKey,
            _deserialize_entry,
            _serialize_entry,
        )

        disk_cache = QualityAwareCache(cache_dir=tmp_path, ttl_s=3600.0)
        await disk_cache.open()

        resp = NormalizedResponse(
            content=Content(parts=(TextPart(text="disk body content"),)),
            finish_reason="stop",
            prompt_tokens=10,
            completion_tokens=20,
            served_route=RouteKey("test/model"),
            served_at=WallTime(time.time()),
            latency_s=0.5,
            cost_usd=0.001,
        )
        entry = _CacheEntry(
            response=resp,
            served_route=RouteKey("test/model"),
            served_iq=77,
            cached_at=time.time(),
        )
        raw = _serialize_entry(entry)
        restored = _deserialize_entry(raw)
        assert restored.served_iq == 77
        assert restored.served_route == RouteKey("test/model")

        key = _CacheKey(
            tenant=TenantId("default"),
            content_hash=b"disk_hash",
            response_format_tag="text",
            schema_hash=None,
            sampling_signature=b"disk_sig",
            workload_tag="chat",
        )

        # Force a write through the real disk path.
        await disk_cache.put(key, resp, served_iq=77)

        # min_iq=80 > 77 -> miss; min_iq=77 -> hit. Confirms the field round-trips
        # through the on-disk format and is consulted at get-time.
        assert await disk_cache.get(key, min_iq=80) is None
        hit = await disk_cache.get(key, min_iq=77)
        assert hit is not None
        assert hit.served_iq == 77

        await disk_cache.close()


# =============================================================================
# T1-D: KeyVault raises on exhaustion
# =============================================================================


class TestKeyVaultExhaustion:
    """Verify KeyVault raises AUTH_EXHAUSTED when no keys are usable."""

    def test_pick_raises_when_all_keys_cooling(self):
        from state.keys import InMemoryKeyVault, KeyState, ProviderKeyConfig

        cfg = {
            ProviderName("test"): ProviderKeyConfig(
                provider=ProviderName("test"),
                api_keys=("key1", "key2"),
            )
        }
        vault = InMemoryKeyVault(cfg)
        for k in vault._providers[ProviderName("test")]:
            k.state = KeyState.COOLING
            k.state_until = float(now_mono()) + 9999.0

        with pytest.raises(ClassifiedError) as exc_info:
            vault.pick(ProviderName("test"))
        assert exc_info.value.cls == ErrorClass.AUTH_EXHAUSTED

    def test_is_key_usable_returns_false_for_dead(self):
        from state.keys import InMemoryKeyVault, KeyState, ProviderKeyConfig

        cfg = {
            ProviderName("test"): ProviderKeyConfig(
                provider=ProviderName("test"),
                api_keys=("key1",),
            )
        }
        vault = InMemoryKeyVault(cfg)
        vault._providers[ProviderName("test")][0].state = KeyState.DEAD

        assert vault.is_key_usable(ProviderName("test"), 0) is False

    def test_is_key_usable_returns_true_for_active(self):
        from state.keys import InMemoryKeyVault, ProviderKeyConfig

        cfg = {
            ProviderName("test"): ProviderKeyConfig(
                provider=ProviderName("test"),
                api_keys=("key1",),
            )
        }
        vault = InMemoryKeyVault(cfg)
        assert vault.is_key_usable(ProviderName("test"), 0) is True


# =============================================================================
# T1-E: ThinkFilter Buffer Accounting
# =============================================================================


class TestThinkFilterAccounting:
    """Verify think filter correctly counts buffered characters."""

    def test_think_chars_buffered_increments(self):
        from orchestration.stream_mux import _ThinkFilter

        f = _ThinkFilter()
        f.feed("<think>")
        assert f._think_chars_buffered == 0  # Just the tag, no content yet

        f.feed("a" * 100)
        assert f._think_chars_buffered == 100

        f.feed("b" * 200)
        assert f._think_chars_buffered == 300

    def test_forced_flush_triggers_at_max_buffer(self):
        from orchestration.stream_mux import _THINK_MAX_BUFFER, _ThinkFilter

        f = _ThinkFilter()
        f.feed("<think>")

        # Feed enough chars to exceed the buffer limit
        chunk_size = 1000
        num_chunks = (_THINK_MAX_BUFFER // chunk_size) + 2
        result = ""
        for _ in range(num_chunks):
            result += f.feed("x" * chunk_size)

        # After exceeding the limit, forced flush should have fired
        assert f._in_think is False
        assert f._think_chars_buffered == 0
        assert len(result) > 0  # Content was flushed

    def test_no_think_content_leaks_before_close(self):
        from orchestration.stream_mux import _ThinkFilter

        f = _ThinkFilter()
        out1 = f.feed("visible <think> hidden")
        assert "visible" in out1
        assert "hidden" not in out1

        out2 = f.feed(" more hidden</think> visible again")
        assert "hidden" not in out2
        assert "visible again" in out2


# =============================================================================
# T1-F: Constant-Time Token Comparison
# =============================================================================


class TestConstantTimeAuth:
    """Verify hmac.compare_digest is used for token comparison."""

    def test_tenant_key_lookup_uses_constant_time(self):
        import inspect

        from edge.middleware.admission import _resolve_tenant_from_headers

        source = inspect.getsource(_resolve_tenant_from_headers)
        assert "hmac.compare_digest" in source
        assert ".get(token)" not in source

    def test_valid_token_still_resolves(self):
        from edge.middleware.admission import _resolve_tenant_from_headers, load_tenant_keys

        load_tenant_keys({"secret-key-12345678901234567890": "tenant-a"})
        scope = {
            "headers": [(b"authorization", b"Bearer secret-key-12345678901234567890")],
        }
        tenant = _resolve_tenant_from_headers(scope)
        assert tenant == TenantId("tenant-a")

    def test_invalid_token_returns_default(self):
        from edge.middleware.admission import _resolve_tenant_from_headers, load_tenant_keys

        load_tenant_keys({"secret-key-12345678901234567890": "tenant-a"})
        scope = {
            "headers": [(b"authorization", b"Bearer wrong-key")],
        }
        tenant = _resolve_tenant_from_headers(scope)
        assert tenant == TenantId("default")

    def test_websocket_auth_uses_constant_time(self):
        import inspect

        from edge.dashboard.websocket import state_stream

        source = inspect.getsource(state_stream)
        assert "hmac.compare_digest" in source
        assert "auth_protocol !=" not in source
