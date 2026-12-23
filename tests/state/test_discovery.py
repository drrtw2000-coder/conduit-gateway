from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from effects.discovery import ModelDiscovery
from kernel.identity import ModelName, ProviderName, RouteKey
from kernel.types import Capability
from state.keys import InMemoryKeyVault, ProviderKeyConfig
from state.routes import (
    CapabilitiesKB,
    InMemoryRouteRegistry,
    ProviderEntry,
    ProvidersConfig,
    _CapDefaults,
)


@pytest.fixture
def base_config():
    providers_cfg = ProvidersConfig(
        providers={
            ProviderName("Cerebras"): ProviderEntry(
                name=ProviderName("Cerebras"),
                api_keys=("key_1",),
                rate_per_sec=15.0,
                burst=30,
                public=False,
            ),
            ProviderName("GeminiPro"): ProviderEntry(
                name=ProviderName("GeminiPro"),
                api_keys=("gemini_key",),
                rate_per_sec=0.5,
                burst=3,
                public=False,
            ),
            ProviderName("Anthropic"): ProviderEntry(
                name=ProviderName("Anthropic"),
                api_keys=("anthropic_key",),
                rate_per_sec=3.0,
                burst=6,
                public=False,
            ),
        },
        keyed_models={
            ProviderName("Cerebras"): (ModelName("llama-3.1-8b"),),
            ProviderName("GeminiPro"): (ModelName("gemini-2.5-flash"),),
            ProviderName("Anthropic"): (ModelName("claude-3-5-haiku-20241022"),),
        },
    )

    defaults = _CapDefaults(
        capabilities=Capability.parse(["CHAT", "STREAMING"]),
        advertised_context=32000,
        honest_context=16000,
        adapter_name="openai_compat",
        iq=50,
        input_per_1m_usd=0.0,
        output_per_1m_usd=0.0,
    )
    caps = CapabilitiesKB(defaults=defaults, rules=[])

    keys = InMemoryKeyVault(
        {
            ProviderName("Cerebras"): ProviderKeyConfig(
                provider=ProviderName("Cerebras"),
                api_keys=("key_1",),
                public=False,
            ),
            ProviderName("GeminiPro"): ProviderKeyConfig(
                provider=ProviderName("GeminiPro"),
                api_keys=("gemini_key",),
                public=False,
            ),
            ProviderName("Anthropic"): ProviderKeyConfig(
                provider=ProviderName("Anthropic"),
                api_keys=("anthropic_key",),
                public=False,
            ),
        }
    )

    return {
        "providers_cfg": providers_cfg,
        "caps": caps,
        "keys": keys,
    }


@pytest.mark.asyncio
async def test_openai_compat_discovery(base_config):
    # Setup mock response
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "data": [
            {"id": "llama-3.3-70b"},
            {"id": "llama-3.1-8b"},
        ]
    }
    mock_response.raise_for_status = MagicMock()

    mock_http = MagicMock(spec=httpx.AsyncClient)
    mock_http.get = AsyncMock(return_value=mock_response)

    discovery = ModelDiscovery(mock_http, base_config["keys"], base_config["providers_cfg"])

    # Only test Cerebras
    models = await discovery._discover_provider(ProviderName("Cerebras"))
    assert models == (ModelName("llama-3.3-70b"), ModelName("llama-3.1-8b"))

    # Assert headers were sent with bearer token
    mock_http.get.assert_called_once()
    args, kwargs = mock_http.get.call_args
    assert kwargs["headers"] == {"Authorization": "Bearer key_1"}


@pytest.mark.asyncio
async def test_gemini_discovery(base_config):
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "models": [
            {
                "name": "models/gemini-2.5-flash",
                "supportedGenerationMethods": ["generateContent"],
            },
            {
                "name": "models/gemini-1.5-pro",
                "supportedGenerationMethods": ["generateContent"],
            },
            {
                "name": "models/unsupported-model",
                "supportedGenerationMethods": ["embedContent"],
            },
        ]
    }
    mock_response.raise_for_status = MagicMock()

    mock_http = MagicMock(spec=httpx.AsyncClient)
    mock_http.get = AsyncMock(return_value=mock_response)

    discovery = ModelDiscovery(mock_http, base_config["keys"], base_config["providers_cfg"])

    models = await discovery._discover_provider(ProviderName("GeminiPro"))
    assert models == (ModelName("gemini-2.5-flash"), ModelName("gemini-1.5-pro"))


@pytest.mark.asyncio
async def test_skip_non_public_no_key(base_config):
    # Setup keyvault with no keys for Cerebras
    keys = InMemoryKeyVault(
        {
            ProviderName("Cerebras"): ProviderKeyConfig(
                provider=ProviderName("Cerebras"),
                api_keys=(),
                public=False,
            ),
        }
    )

    # Also clear static config api_keys to align with the mock keyvault setup
    providers = dict(base_config["providers_cfg"].providers)
    providers[ProviderName("Cerebras")] = replace(
        providers[ProviderName("Cerebras")],
        api_keys=(),
    )
    providers_cfg = replace(base_config["providers_cfg"], providers=providers)

    mock_http = MagicMock(spec=httpx.AsyncClient)
    discovery = ModelDiscovery(mock_http, keys, providers_cfg)

    models = await discovery._discover_provider(ProviderName("Cerebras"))
    # Should return None because no API key is available and provider is not public
    assert models is None
    mock_http.get.assert_not_called()


@pytest.mark.asyncio
async def test_registry_refresh_updates_and_falls_back(base_config):
    mock_http = MagicMock(spec=httpx.AsyncClient)
    registry = InMemoryRouteRegistry(base_config["providers_cfg"], base_config["caps"], mock_http)

    # Initially contains static models
    assert registry.get(RouteKey("Cerebras/llama-3.1-8b")) is not None
    assert registry.get(RouteKey("Cerebras/llama-3.3-70b")) is None

    # 1. Success case: discovery returns new models
    mock_discovery = MagicMock(spec=ModelDiscovery)
    mock_discovery.model_metadata = {}
    mock_discovery.get_cached_models = MagicMock(return_value=None)
    mock_discovery.discover = AsyncMock(
        return_value={
            ProviderName("Cerebras"): (ModelName("llama-3.3-70b"), ModelName("llama-3.1-8b")),
            ProviderName("GeminiPro"): (),  # Empty result should not update/clear GeminiPro
        }
    )

    delta = await registry.refresh(mock_discovery)

    assert len(delta.added) == 1
    assert delta.added[0].key == RouteKey("Cerebras/llama-3.3-70b")
    assert registry.get(RouteKey("Cerebras/llama-3.3-70b")) is not None

    # GeminiPro was not updated since discovery returned empty list
    assert registry.get(RouteKey("GeminiPro/gemini-2.5-flash")) is not None

    # 2. Failure case: discovery returns empty dict
    mock_discovery.discover = AsyncMock(return_value={})

    # Clear delta
    delta = await registry.refresh(mock_discovery)
    assert len(delta.added) == 0
    assert len(delta.removed) == 0

    # Old models are still preserved
    assert registry.get(RouteKey("Cerebras/llama-3.3-70b")) is not None


@pytest.mark.asyncio
async def test_openrouter_only_discovers_free_models():
    """Verify the dedicated OpenRouter fetcher filters out paid models."""
    providers_cfg = ProvidersConfig(
        providers={
            ProviderName("OpenRouter"): ProviderEntry(
                name=ProviderName("OpenRouter"),
                api_keys=("or-key",),
                rate_per_sec=5.0,
                burst=10,
                public=False,
            ),
        },
        keyed_models={
            ProviderName("OpenRouter"): (ModelName("meta-llama/llama-3.3-70b-instruct:free"),),
        },
    )

    keys = InMemoryKeyVault(
        {
            ProviderName("OpenRouter"): ProviderKeyConfig(
                provider=ProviderName("OpenRouter"),
                api_keys=("or-key",),
                public=False,
            ),
        }
    )

    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "data": [
            {"id": "meta-llama/llama-3.3-70b-instruct:free"},
            {"id": "google/gemma-3-27b-it:free"},
            {"id": "openai/gpt-4o-mini"},  # paid — must be excluded
            {"id": "anthropic/claude-3.5-sonnet"},  # paid — must be excluded
            {"id": "deepseek/deepseek-r1-0528:free"},
        ]
    }
    mock_response.raise_for_status = MagicMock()

    mock_http = MagicMock(spec=httpx.AsyncClient)
    mock_http.get = AsyncMock(return_value=mock_response)

    discovery = ModelDiscovery(mock_http, keys, providers_cfg)
    models = await discovery._discover_provider(ProviderName("OpenRouter"))

    assert models is not None
    assert len(models) == 3
    assert ModelName("meta-llama/llama-3.3-70b-instruct:free") in models
    assert ModelName("google/gemma-3-27b-it:free") in models
    assert ModelName("deepseek/deepseek-r1-0528:free") in models
    # Paid models must NOT appear
    assert ModelName("openai/gpt-4o-mini") not in models
    assert ModelName("anthropic/claude-3.5-sonnet") not in models

    # Verify the correct URL was called
    mock_http.get.assert_called_once()
    args, kwargs = mock_http.get.call_args
    assert args[0] == "https://openrouter.ai/api/v1/models"


@pytest.mark.asyncio
async def test_github_discovery_skipped_when_retired():
    """GitHub Models retired July 2026: discovery must be skipped (no GET)."""
    from effects.provider_registry import get_endpoint

    providers_cfg = ProvidersConfig(
        providers={
            ProviderName("GitHub"): ProviderEntry(
                name=ProviderName("GitHub"),
                api_keys=("gh-key",),
                rate_per_sec=2.0,
                burst=4,
                public=False,
            ),
        },
        keyed_models={
            ProviderName("GitHub"): (),
        },
    )

    keys = InMemoryKeyVault(
        {
            ProviderName("GitHub"): ProviderKeyConfig(
                provider=ProviderName("GitHub"),
                api_keys=("gh-key",),
                public=False,
            ),
        }
    )

    mock_http = MagicMock(spec=httpx.AsyncClient)

    discovery = ModelDiscovery(mock_http, keys, providers_cfg)
    models = await discovery._discover_provider(ProviderName("GitHub"))

    # Retired service → no model listing is attempted.
    assert models is None
    mock_http.get.assert_not_called()

    # Registry must declare GitHub as non-discoverable.
    assert get_endpoint(ProviderName("GitHub")).discovery_url is None


@pytest.mark.asyncio
async def test_llm7_discovery():
    """Verify that LLM7 discovery handles plain list format correctly."""
    providers_cfg = ProvidersConfig(
        providers={
            ProviderName("LLM7"): ProviderEntry(
                name=ProviderName("LLM7"),
                api_keys=("llm7-key",),
                rate_per_sec=4.0,
                burst=8,
                public=False,
            ),
        },
        keyed_models={
            ProviderName("LLM7"): (),
        },
    )

    keys = InMemoryKeyVault(
        {
            ProviderName("LLM7"): ProviderKeyConfig(
                provider=ProviderName("LLM7"),
                api_keys=("llm7-key",),
                public=False,
            ),
        }
    )

    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = [
        "deepseek-v4-flash",
        "qwen3-235b",
    ]
    mock_response.raise_for_status = MagicMock()

    mock_http = MagicMock(spec=httpx.AsyncClient)
    mock_http.get = AsyncMock(return_value=mock_response)

    discovery = ModelDiscovery(mock_http, keys, providers_cfg)
    models = await discovery._discover_provider(ProviderName("LLM7"))

    assert models == (ModelName("deepseek-v4-flash"), ModelName("qwen3-235b"))

    # Verify the correct URL was called
    mock_http.get.assert_called_once()
    args, kwargs = mock_http.get.call_args
    assert args[0] == "https://api.llm7.io/v1/models"


@pytest.mark.asyncio
async def test_llm7_anonymous_discovery():
    """FIX 1.3: LLM7 must discover models without any API key present."""
    providers_cfg = ProvidersConfig(
        providers={
            ProviderName("LLM7"): ProviderEntry(
                name=ProviderName("LLM7"),
                api_keys=(),
                rate_per_sec=4.0,
                burst=8,
                public=True,
            ),
        },
        keyed_models={
            ProviderName("LLM7"): (),
        },
    )

    keys = InMemoryKeyVault(
        {
            ProviderName("LLM7"): ProviderKeyConfig(
                provider=ProviderName("LLM7"),
                api_keys=(),
                public=True,
            ),
        }
    )

    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = [
        "deepseek-v4-flash",
        "qwen3-235b",
    ]
    mock_response.raise_for_status = MagicMock()

    mock_http = MagicMock(spec=httpx.AsyncClient)
    mock_http.get = AsyncMock(return_value=mock_response)

    discovery = ModelDiscovery(mock_http, keys, providers_cfg)
    models = await discovery._discover_provider(ProviderName("LLM7"))

    assert models == (ModelName("deepseek-v4-flash"), ModelName("qwen3-235b"))

    # No API key must be sent (anonymous listing works).
    mock_http.get.assert_called_once()
    args, kwargs = mock_http.get.call_args
    assert args[0] == "https://api.llm7.io/v1/models"
    assert kwargs["headers"] == {}


@pytest.mark.asyncio
async def test_aionlabs_discovery():
    """Verify that AionLabs discovery handles custom models object format correctly."""
    providers_cfg = ProvidersConfig(
        providers={
            ProviderName("AionLabs"): ProviderEntry(
                name=ProviderName("AionLabs"),
                api_keys=("aionlabs-key",),
                rate_per_sec=4.0,
                burst=8,
                public=False,
            ),
        },
        keyed_models={
            ProviderName("AionLabs"): (),
        },
    )

    keys = InMemoryKeyVault(
        {
            ProviderName("AionLabs"): ProviderKeyConfig(
                provider=ProviderName("AionLabs"),
                api_keys=("aionlabs-key",),
                public=False,
            ),
        }
    )

    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "models": [
            {"id": "aion-labs/aion-1.0-mini"},
            {"id": "aion-labs/aion-2.0"},
        ]
    }
    mock_response.raise_for_status = MagicMock()

    mock_http = MagicMock(spec=httpx.AsyncClient)
    mock_http.get = AsyncMock(return_value=mock_response)

    discovery = ModelDiscovery(mock_http, keys, providers_cfg)
    models = await discovery._discover_provider(ProviderName("AionLabs"))

    assert models == (ModelName("aion-labs/aion-1.0-mini"), ModelName("aion-labs/aion-2.0"))

    # Verify the correct URL was called
    mock_http.get.assert_called_once()
    args, kwargs = mock_http.get.call_args
    assert args[0] == "https://api.aionlabs.ai/v1/models"


@pytest.mark.asyncio
async def test_ollama_discovery():
    """Verify that Ollama discovery handles OpenAI-compatible list format correctly."""
    providers_cfg = ProvidersConfig(
        providers={
            ProviderName("Ollama"): ProviderEntry(
                name=ProviderName("Ollama"),
                api_keys=("ollama-key",),
                rate_per_sec=4.0,
                burst=8,
                public=False,
            ),
        },
        keyed_models={
            ProviderName("Ollama"): (),
        },
    )

    keys = InMemoryKeyVault(
        {
            ProviderName("Ollama"): ProviderKeyConfig(
                provider=ProviderName("Ollama"),
                api_keys=("ollama-key",),
                public=False,
            ),
        }
    )

    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "data": [
            {"id": "gemma3:4b"},
            {"id": "rnj-1:8b"},
        ]
    }
    mock_response.raise_for_status = MagicMock()

    mock_http = MagicMock(spec=httpx.AsyncClient)
    mock_http.get = AsyncMock(return_value=mock_response)

    discovery = ModelDiscovery(mock_http, keys, providers_cfg)
    models = await discovery._discover_provider(ProviderName("Ollama"))

    assert models == (ModelName("gemma3:4b"), ModelName("rnj-1:8b"))

    # Verify the correct URL was called
    mock_http.get.assert_called_once()
    args, kwargs = mock_http.get.call_args
    assert args[0] == "https://ollama.com/v1/models"


@pytest.mark.asyncio
async def test_kilo_discovery_only_discovers_free_models():
    """Verify the dedicated Kilo fetcher filters out paid models."""
    providers_cfg = ProvidersConfig(
        providers={
            ProviderName("Kilo"): ProviderEntry(
                name=ProviderName("Kilo"),
                api_keys=("kilo-key",),
                rate_per_sec=5.0,
                burst=10,
                public=False,
            ),
        },
        keyed_models={
            ProviderName("Kilo"): (),
        },
    )

    keys = InMemoryKeyVault(
        {
            ProviderName("Kilo"): ProviderKeyConfig(
                provider=ProviderName("Kilo"),
                api_keys=("kilo-key",),
                public=False,
            ),
        }
    )

    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "data": [
            {"id": "kilo-auto/free"},
            {"id": "kilo-auto/frontier"},  # paid - must be excluded
            {"id": "nvidia/nemotron-3-ultra-550b-a55b:free"},
            {"id": "qwen/qwen3-235b-a22b"},  # paid - must be excluded
            {"id": "nex-agi/nex-n2-pro:free"},
        ]
    }
    mock_response.raise_for_status = MagicMock()

    mock_http = MagicMock(spec=httpx.AsyncClient)
    mock_http.get = AsyncMock(return_value=mock_response)

    discovery = ModelDiscovery(mock_http, keys, providers_cfg)
    models = await discovery._discover_provider(ProviderName("Kilo"))

    assert models is not None
    assert len(models) == 3
    assert ModelName("kilo-auto/free") in models
    assert ModelName("nvidia/nemotron-3-ultra-550b-a55b:free") in models
    assert ModelName("nex-agi/nex-n2-pro:free") in models
    assert ModelName("kilo-auto/frontier") not in models
    assert ModelName("qwen/qwen3-235b-a22b") not in models

    # Verify the correct URL was called
    mock_http.get.assert_called_once()
    args, kwargs = mock_http.get.call_args
    assert args[0] == "https://api.kilo.ai/api/gateway/models"
