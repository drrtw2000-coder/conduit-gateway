"""
Tests for the unified provider endpoint registry (Phase 1, Fix 1.1).

Covers the structural-correctness verification checklist:
  - every provider lives in exactly one map (the registry)
  - key flags are correct (LLM7 anonymous, Anthropic no discovery)
  - the Ollama/adapter mismatch is resolved
  - Novita's v1 discovery vs v3 adapter split is preserved
"""

from effects.provider_registry import (
    PROVIDER_ENDPOINTS,
    get_endpoint,
    iter_openai_compat_endpoints,
)
from kernel.identity import ProviderName


def test_registry_is_single_source_of_truth():
    # GitHub is included (retired, but still wired for probe + adapter).
    assert len(PROVIDER_ENDPOINTS) == 21

    expected = {
        "Groq",
        "Cerebras",
        "Together",
        "DeepInfra",
        "Mistral",
        "SambaNova",
        "DeepSeek",
        "Fireworks",
        "Novita",
        "Nvidia",
        "Kilo",
        "ModelScope",
        "Friendli",
        "OpenRouter",
        "LLM7",
        "AionLabs",
        "Ollama",
        "Gemini",
        "GeminiPro",
        "Anthropic",
        "GitHub",
    }
    assert {str(p) for p in PROVIDER_ENDPOINTS} == expected


def test_no_api_key_leaked_in_registry_urls():
    for ep in PROVIDER_ENDPOINTS.values():
        for url in (ep.base_url, ep.discovery_url, ep.probe_url):
            if url:
                assert "key=" not in url, f"{ep.name} URL leaks a key param: {url}"


def test_llm7_allows_anonymous_discovery():
    ep = get_endpoint(ProviderName("LLM7"))
    assert ep is not None
    assert ep.requires_key_for_discovery is False


def test_anthropic_has_no_discovery_url():
    ep = get_endpoint(ProviderName("Anthropic"))
    assert ep is not None
    assert ep.discovery_url is None
    assert ep.adapter_name == "anthropic"


def test_ollama_discovery_and_adapter_share_base_url():
    ep = get_endpoint(ProviderName("Ollama"))
    assert ep is not None
    assert ep.base_url == "https://ollama.com/v1"
    assert ep.discovery_url == "https://ollama.com/v1/models"


def test_novita_adapter_v3_discovery_v1():
    ep = get_endpoint(ProviderName("Novita"))
    assert ep is not None
    assert ep.base_url.startswith("https://api.novita.ai/v3/openai")
    assert ep.discovery_url.startswith("https://api.novita.ai/v1/models")


def test_iter_openai_compat_excludes_non_compat_adapters():
    names = {str(ep.name) for ep in iter_openai_compat_endpoints()}
    # Gemini / GeminiPro / Anthropic use dedicated adapters.
    assert "Gemini" not in names
    assert "GeminiPro" not in names
    assert "Anthropic" not in names
    # The 18 OpenAI-compat providers (incl. GitHub) are present.
    assert "GitHub" in names
    assert "Ollama" in names
    assert len(names) == 18


def test_get_endpoint_unknown_returns_none():
    assert get_endpoint(ProviderName("DoesNotExist")) is None


def test_gemini_key_in_header_not_url():
    ep = get_endpoint(ProviderName("Gemini"))
    assert ep is not None
    # FIX 1.4: discovery URL carries no query-string key.
    assert "?" not in ep.discovery_url
