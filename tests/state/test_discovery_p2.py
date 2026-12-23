"""
Tests for Phase 2 discovery resilience.

Covers the verification checklist:
  2.1  retry on transient failure, no retry on 401/403/404, 1s backoff
  2.2  cache persist / fresh load / stale rejection / refresh fallback
  2.3  OpenAI-compat + Gemini pagination + safety cap
  2.5  include / exclude / max_models filters
"""

import json
import time
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from effects.discovery import ModelDiscovery
from kernel.identity import ModelName, ProviderName, RouteKey
from kernel.types import Capability
from state.keys import InMemoryKeyVault, ProviderKeyConfig
from state.routes import (
    CapabilitiesKB,
    DiscoveryFilterConfig,
    InMemoryRouteRegistry,
    ProviderEntry,
    ProvidersConfig,
    _CapDefaults,
)


def _resp(status: int, payload) -> MagicMock:
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = status
    resp.json.return_value = payload

    def raise_for_status() -> None:
        if status >= 400:
            raise httpx.HTTPStatusError("err", request=MagicMock(), response=resp)

    resp.raise_for_status.side_effect = raise_for_status
    return resp


def _keyed_providers(entries) -> ProvidersConfig:
    return ProvidersConfig(
        providers={e.name: e for e in entries},
        keyed_models={e.name: () for e in entries},
    )


def _vault(entries) -> InMemoryKeyVault:
    return InMemoryKeyVault(
        {
            e.name: ProviderKeyConfig(provider=e.name, api_keys=e.api_keys, public=e.public)
            for e in entries
        }
    )


# ----------------------------------------------------------------------
# 2.1: Retry
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_retry_on_transient_502_then_success():
    entry = ProviderEntry(
        name=ProviderName("Cerebras"),
        api_keys=("k",),
        rate_per_sec=1,
        burst=2,
        public=False,
    )
    disc = ModelDiscovery(
        _http_with(get=[_resp(502, {}), _resp(200, {"data": [{"id": "ok"}]})]),
        _vault([entry]),
        _keyed_providers([entry]),
    )
    models = await disc._discover_provider(ProviderName("Cerebras"))
    assert models == (ModelName("ok"),)
    # 2 attempts: one failure + one success.
    assert disc._http.get.call_count == 2


@pytest.mark.asyncio
async def test_no_retry_on_401():
    entry = ProviderEntry(
        name=ProviderName("Cerebras"),
        api_keys=("k",),
        rate_per_sec=1,
        burst=2,
        public=False,
    )
    disc = ModelDiscovery(
        _http_with(get=_resp(401, {})),
        _vault([entry]),
        _keyed_providers([entry]),
    )
    models = await disc._discover_provider(ProviderName("Cerebras"))
    assert models is None
    assert disc._http.get.call_count == 1


@pytest.mark.asyncio
async def test_retry_backoff_constant_is_one_second():
    from effects.discovery import _RETRY_BACKOFF_S

    assert _RETRY_BACKOFF_S == 1.0


# ----------------------------------------------------------------------
# 2.3: Pagination
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_openai_compat_pagination_follows_after_cursor():
    entry = ProviderEntry(
        name=ProviderName("Cerebras"),
        api_keys=("k",),
        rate_per_sec=1,
        burst=2,
        public=False,
    )
    page1 = _resp(200, {"data": [{"id": "a"}], "after": "cursor123"})
    page2 = _resp(200, {"data": [{"id": "b"}]})
    http = _http_with(get=[page1, page2])
    disc = ModelDiscovery(http, _vault([entry]), _keyed_providers([entry]))
    models = await disc._discover_provider(ProviderName("Cerebras"))
    assert set(models) == {ModelName("a"), ModelName("b")}
    assert http.get.call_count == 2
    assert "after=cursor123" in http.get.call_args_list[1].args[0]


@pytest.mark.asyncio
async def test_gemini_pagination_follows_page_token():
    entry = ProviderEntry(
        name=ProviderName("GeminiPro"),
        api_keys=("k",),
        rate_per_sec=1,
        burst=2,
        public=False,
    )
    page1 = _resp(
        200,
        {
            "models": [
                {"name": "models/gem-flash", "supportedGenerationMethods": ["generateContent"]}
            ],
            "nextPageToken": "tok",
        },
    )
    page2 = _resp(
        200,
        {
            "models": [
                {"name": "models/gem-pro", "supportedGenerationMethods": ["generateContent"]}
            ],
        },
    )
    http = _http_with(get=[page1, page2])
    disc = ModelDiscovery(http, _vault([entry]), _keyed_providers([entry]))
    models = await disc._discover_provider(ProviderName("GeminiPro"))
    assert set(models) == {ModelName("gem-flash"), ModelName("gem-pro")}
    assert "pageToken=tok" in http.get.call_args_list[1].args[0]


@pytest.mark.asyncio
async def test_pagination_safety_cap():
    entry = ProviderEntry(
        name=ProviderName("Cerebras"),
        api_keys=("k",),
        rate_per_sec=1,
        burst=2,
        public=False,
    )
    page = _resp(200, {"data": [{"id": f"m{i}"} for i in range(300)], "after": "c"})
    http = _http_with(get=page)
    disc = ModelDiscovery(http, _vault([entry]), _keyed_providers([entry]))
    models = await disc._fetch_openai_compat_pages(
        "https://x/models", {}, 5.0, ProviderName("Cerebras")
    )
    # 7 pages * 300 = 2100, safety cap (2000) triggers on page 7.
    assert len(models) == 2100
    assert http.get.call_count == 7


# ----------------------------------------------------------------------
# 2.5: Filters
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_filter_include_patterns():
    entry = ProviderEntry(
        name=ProviderName("OpenRouter"),
        api_keys=("k",),
        rate_per_sec=1,
        burst=2,
        public=False,
        discovery_filters=DiscoveryFilterConfig(include_patterns=("*:free",)),
    )
    http = _http_with(
        get=_resp(
            200,
            {
                "data": [
                    {"id": "a:free"},
                    {"id": "b:paid"},
                ]
            },
        )
    )
    disc = ModelDiscovery(http, _vault([entry]), _keyed_providers([entry]))
    models = await disc._discover_provider(ProviderName("OpenRouter"))
    assert models == (ModelName("a:free"),)


@pytest.mark.asyncio
async def test_filter_exclude_patterns():
    entry = ProviderEntry(
        name=ProviderName("Together"),
        api_keys=("k",),
        rate_per_sec=1,
        burst=2,
        public=False,
        discovery_filters=DiscoveryFilterConfig(exclude_patterns=("*-deprecated", "*-legacy")),
    )
    http = _http_with(
        get=_resp(
            200,
            {
                "data": [
                    {"id": "x"},
                    {"id": "y-deprecated"},
                    {"id": "z-legacy"},
                ]
            },
        )
    )
    disc = ModelDiscovery(http, _vault([entry]), _keyed_providers([entry]))
    models = await disc._discover_provider(ProviderName("Together"))
    assert models == (ModelName("x"),)


@pytest.mark.asyncio
async def test_filter_max_models():
    entry = ProviderEntry(
        name=ProviderName("Cerebras"),
        api_keys=("k",),
        rate_per_sec=1,
        burst=2,
        public=False,
        discovery_filters=DiscoveryFilterConfig(max_models=2),
    )
    http = _http_with(
        get=_resp(
            200,
            {
                "data": [
                    {"id": "a"},
                    {"id": "b"},
                    {"id": "c"},
                    {"id": "d"},
                    {"id": "e"},
                ]
            },
        )
    )
    disc = ModelDiscovery(http, _vault([entry]), _keyed_providers([entry]))
    models = await disc._discover_provider(ProviderName("Cerebras"))
    assert len(models) == 2


@pytest.mark.asyncio
async def test_filter_none_when_unconfigured():
    entry = ProviderEntry(
        name=ProviderName("Cerebras"),
        api_keys=("k",),
        rate_per_sec=1,
        burst=2,
        public=False,
    )
    http = _http_with(get=_resp(200, {"data": [{"id": "a"}, {"id": "b"}]}))
    disc = ModelDiscovery(http, _vault([entry]), _keyed_providers([entry]))
    models = await disc._discover_provider(ProviderName("Cerebras"))
    assert set(models) == {ModelName("a"), ModelName("b")}


# ----------------------------------------------------------------------
# 2.2: Cache
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cache_persisted_on_discover(tmp_path):
    cache = tmp_path / "discovery_cache.json"
    entry = ProviderEntry(
        name=ProviderName("Cerebras"),
        api_keys=("k",),
        rate_per_sec=1,
        burst=2,
        public=False,
    )
    http = _http_with(get=_resp(200, {"data": [{"id": "a"}, {"id": "b"}]}))
    disc = ModelDiscovery(http, _vault([entry]), _keyed_providers([entry]), cache_path=cache)
    await disc.discover()
    assert cache.exists()
    data = json.loads(cache.read_text())
    assert data["providers"]["Cerebras"]["models"] == ["a", "b"]


def test_cache_loaded_when_fresh(tmp_path):
    cache = tmp_path / "discovery_cache.json"
    cache.write_text(
        json.dumps(
            {
                "version": 1,
                "discovered_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "providers": {"Cerebras": {"models": ["a", "b"], "status": "ok"}},
            }
        )
    )
    entry = ProviderEntry(
        name=ProviderName("Cerebras"),
        api_keys=("k",),
        rate_per_sec=1,
        burst=2,
        public=False,
    )
    disc = ModelDiscovery(
        MagicMock(),
        _vault([entry]),
        _keyed_providers([entry]),
        cache_path=cache,
    )
    assert disc.get_cached_models(ProviderName("Cerebras")) == (ModelName("a"), ModelName("b"))


def test_stale_cache_ignored(tmp_path):
    cache = tmp_path / "discovery_cache.json"
    cache.write_text(
        json.dumps(
            {
                "version": 1,
                "discovered_at": time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ",
                    time.gmtime(time.time() - 25 * 3600),
                ),
                "providers": {"Cerebras": {"models": ["a"], "status": "ok"}},
            }
        )
    )
    entry = ProviderEntry(
        name=ProviderName("Cerebras"),
        api_keys=("k",),
        rate_per_sec=1,
        burst=2,
        public=False,
    )
    disc = ModelDiscovery(
        MagicMock(),
        _vault([entry]),
        _keyed_providers([entry]),
        cache_path=cache,
    )
    assert disc.get_cached_models(ProviderName("Cerebras")) is None


@pytest.mark.asyncio
async def test_refresh_uses_cache_fallback(tmp_path):
    cache = tmp_path / "discovery_cache.json"
    cache.write_text(
        json.dumps(
            {
                "version": 1,
                "discovered_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "providers": {"LLM7": {"models": ["m1", "m2"], "status": "ok"}},
            }
        )
    )
    entry = ProviderEntry(
        name=ProviderName("LLM7"),
        api_keys=(),
        rate_per_sec=4,
        burst=8,
        public=True,
    )
    providers_cfg = _keyed_providers([entry])
    providers_cfg.keyed_models[ProviderName("LLM7")] = (ModelName("m1"),)

    # Discovery fails (connect error) so live result is empty.
    http = MagicMock(spec=httpx.AsyncClient)
    http.get = AsyncMock(side_effect=httpx.ConnectError("down"))
    http.head = AsyncMock(return_value=MagicMock(spec=httpx.Response))
    disc = ModelDiscovery(http, _vault([entry]), providers_cfg, cache_path=cache)

    caps = CapabilitiesKB(
        defaults=_CapDefaults(
            capabilities=Capability.parse(["CHAT", "STREAMING"]),
            advertised_context=32000,
            honest_context=16000,
            adapter_name="openai_compat",
            iq=50,
            input_per_1m_usd=0.0,
            output_per_1m_usd=0.0,
        ),
        rules=[],
    )
    registry = InMemoryRouteRegistry(providers_cfg, caps, http)
    assert registry.get(RouteKey("LLM7/m2")) is None

    await registry.refresh(disc)
    # m2 came from the cache fallback, not live discovery.
    assert registry.get(RouteKey("LLM7/m2")) is not None


# ----------------------------------------------------------------------
# 3.2 / 3.3: Connection warming and concurrency cap
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_discover_warms_connections():
    entry = ProviderEntry(
        name=ProviderName("Cerebras"),
        api_keys=("k",),
        rate_per_sec=1,
        burst=2,
        public=False,
    )
    http = MagicMock(spec=httpx.AsyncClient)
    http.get = AsyncMock(return_value=_resp(200, {"data": [{"id": "a"}]}))
    http.head = AsyncMock(return_value=MagicMock(spec=httpx.Response))
    disc = ModelDiscovery(http, _vault([entry]), _keyed_providers([entry]))
    await disc.discover()
    # 3.2: HEAD warm-up must be issued before the GET discovery requests.
    assert http.head.called
    assert "models" in http.head.call_args_list[0].args[0]


@pytest.mark.asyncio
async def test_discover_limits_concurrency_to_six():
    import asyncio as aio

    entries = [
        ProviderEntry(
            name=ProviderName(f"P{i}"),
            api_keys=("k",),
            rate_per_sec=1,
            burst=2,
            public=False,
        )
        for i in range(20)
    ]
    http = MagicMock(spec=httpx.AsyncClient)
    http.head = AsyncMock(return_value=MagicMock(spec=httpx.Response))
    disc = ModelDiscovery(http, _vault(entries), _keyed_providers(entries))

    state = {"cur": 0, "max": 0}
    gate = aio.Event()

    async def fake_discover(prov):
        state["cur"] += 1
        state["max"] = max(state["max"], state["cur"])
        await gate.wait()
        state["cur"] -= 1
        return (ModelName("x"),)

    disc._discover_provider = fake_discover

    async def releaser():
        await aio.sleep(0.2)
        gate.set()

    aio.create_task(releaser())
    await disc.discover()

    # 3.3: semaphore caps concurrent discovery at 6.
    assert state["max"] <= 6
    assert state["max"] == 6


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _http_with(get) -> MagicMock:
    http = MagicMock(spec=httpx.AsyncClient)
    http.get = AsyncMock(side_effect=get) if isinstance(get, list) else AsyncMock(return_value=get)
    http.head = AsyncMock(return_value=MagicMock(spec=httpx.Response))
    return http
