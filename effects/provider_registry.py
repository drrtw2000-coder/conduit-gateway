"""
Unified provider endpoint registry.

Single source of truth for all provider network endpoints, eliminating
the three divergent registries that previously existed:

  BEFORE (three separate, manually maintained maps that drift):
    - _DISCOVERY_URLS      in effects/discovery.py   (14 entries)
    - _PROBE_URLS          in edge/health.py         (19 entries)
    - openai_compat_providers in orchestration/wire.py (18 entries)

  AFTER (one registry; zero drift):
    - PROVIDER_ENDPOINTS   in effects/provider_registry.py

Every consumer (discovery, health probes, adapter wiring) reads from
this single registry. Adding a new provider requires exactly ONE edit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from kernel.identity import ProviderName

__all__ = [
    "PROVIDER_ENDPOINTS",
    "ProviderEndpoint",
    "get_endpoint",
    "iter_openai_compat_endpoints",
]


@dataclass(frozen=True, slots=True)
class ProviderEndpoint:
    """Immutable descriptor for every network surface of a provider."""

    name: ProviderName

    # Adapter base URL — used by OpenAICompatAdapter / adapter registry.
    # Empty string means "no OpenAI-compat adapter" (e.g. Anthropic, Gemini).
    base_url: str = ""

    # Full URL for model-listing discovery (GET).
    # None → no discovery endpoint; fall back to static keyed_models.
    discovery_url: str | None = None

    # Full URL for deep-health probe (GET).
    # None → skip probe, assume reachable.
    probe_url: str | None = None

    # Whether an API key is required to call the discovery endpoint.
    # False for providers that allow anonymous model listing (e.g. LLM7).
    requires_key_for_discovery: bool = True

    # Per-provider discovery timeout in seconds.
    # Tuned per provider: localhost is fast, ModelScope is slow.
    discovery_timeout_s: float = 10.0

    # Quirk flags forwarded to OpenAICompatConfig.
    quirks: frozenset[str] = frozenset()

    # Which adapter handles inference calls for this provider.
    # "openai_compat" | "anthropic" | "gemini"
    adapter_name: str = "openai_compat"


# ---------------------------------------------------------------------------
# THE REGISTRY — single source of truth
# ---------------------------------------------------------------------------

PROVIDER_ENDPOINTS: Final[dict[ProviderName, ProviderEndpoint]] = {
    # ── OpenAI-compat providers with discovery ──────────────────────────
    ProviderName("Groq"): ProviderEndpoint(
        name=ProviderName("Groq"),
        base_url="https://api.groq.com/openai/v1",
        discovery_url="https://api.groq.com/openai/v1/models",
        probe_url="https://api.groq.com/openai/v1/models",
        requires_key_for_discovery=True,
        discovery_timeout_s=5.0,
        quirks=frozenset({"reasoning"}),
    ),
    ProviderName("Cerebras"): ProviderEndpoint(
        name=ProviderName("Cerebras"),
        base_url="https://api.cerebras.ai/v1",
        discovery_url="https://api.cerebras.ai/v1/models",
        probe_url="https://api.cerebras.ai/v1/models",
        requires_key_for_discovery=True,
        discovery_timeout_s=5.0,
    ),
    ProviderName("Together"): ProviderEndpoint(
        name=ProviderName("Together"),
        base_url="https://api.together.xyz/v1",
        discovery_url="https://api.together.xyz/v1/models",
        probe_url="https://api.together.xyz/v1/models",
        requires_key_for_discovery=True,
        discovery_timeout_s=8.0,
    ),
    ProviderName("DeepInfra"): ProviderEndpoint(
        name=ProviderName("DeepInfra"),
        base_url="https://api.deepinfra.com/v1/openai",
        discovery_url="https://api.deepinfra.com/v1/openai/models",
        probe_url="https://api.deepinfra.com/v1/openai/models",
        requires_key_for_discovery=True,
        discovery_timeout_s=8.0,
    ),
    ProviderName("Mistral"): ProviderEndpoint(
        name=ProviderName("Mistral"),
        base_url="https://api.mistral.ai/v1",
        discovery_url="https://api.mistral.ai/v1/models",
        probe_url="https://api.mistral.ai/v1/models",
        requires_key_for_discovery=True,
        discovery_timeout_s=5.0,
    ),
    ProviderName("SambaNova"): ProviderEndpoint(
        name=ProviderName("SambaNova"),
        base_url="https://api.sambanova.ai/v1",
        discovery_url="https://api.sambanova.ai/v1/models",
        probe_url="https://api.sambanova.ai/v1/models",
        requires_key_for_discovery=True,
        discovery_timeout_s=8.0,
    ),
    ProviderName("DeepSeek"): ProviderEndpoint(
        name=ProviderName("DeepSeek"),
        base_url="https://api.deepseek.com/v1",
        discovery_url="https://api.deepseek.com/v1/models",
        probe_url="https://api.deepseek.com/v1/models",
        requires_key_for_discovery=True,
        discovery_timeout_s=8.0,
        quirks=frozenset({"reasoning"}),
    ),
    ProviderName("Fireworks"): ProviderEndpoint(
        name=ProviderName("Fireworks"),
        base_url="https://api.fireworks.ai/inference/v1",
        discovery_url="https://api.fireworks.ai/inference/v1/models",
        probe_url="https://api.fireworks.ai/inference/v1/models",
        requires_key_for_discovery=True,
        discovery_timeout_s=8.0,
    ),
    ProviderName("Novita"): ProviderEndpoint(
        name=ProviderName("Novita"),
        # NOTE: adapter uses v3/openai, discovery uses v1 — intentional,
        # Novita's models endpoint lives on v1 while chat lives on v3.
        base_url="https://api.novita.ai/v3/openai",
        discovery_url="https://api.novita.ai/v1/models",
        probe_url="https://api.novita.ai/v1/models",
        requires_key_for_discovery=True,
        discovery_timeout_s=8.0,
    ),
    ProviderName("Nvidia"): ProviderEndpoint(
        name=ProviderName("Nvidia"),
        base_url="https://integrate.api.nvidia.com/v1",
        discovery_url="https://integrate.api.nvidia.com/v1/models",
        probe_url="https://integrate.api.nvidia.com/v1/models",
        requires_key_for_discovery=True,
        discovery_timeout_s=10.0,
    ),
    ProviderName("Kilo"): ProviderEndpoint(
        name=ProviderName("Kilo"),
        base_url="https://api.kilo.ai/api/gateway",
        discovery_url="https://api.kilo.ai/api/gateway/models",
        probe_url="https://api.kilo.ai/api/gateway/models",
        requires_key_for_discovery=True,
        discovery_timeout_s=8.0,
        quirks=frozenset({"reasoning"}),
    ),
    ProviderName("ModelScope"): ProviderEndpoint(
        name=ProviderName("ModelScope"),
        base_url="https://api-inference.modelscope.ai/v1",
        discovery_url="https://api-inference.modelscope.ai/v1/models",
        probe_url="https://api-inference.modelscope.ai/v1/models",
        requires_key_for_discovery=True,
        discovery_timeout_s=15.0,
        quirks=frozenset({"reasoning"}),
    ),
    ProviderName("Friendli"): ProviderEndpoint(
        name=ProviderName("Friendli"),
        base_url="https://api.friendli.ai/serverless/v1",
        discovery_url="https://api.friendli.ai/serverless/v1/models",
        probe_url="https://api.friendli.ai/serverless/v1/models",
        requires_key_for_discovery=True,
        discovery_timeout_s=8.0,
        quirks=frozenset({"reasoning"}),
    ),
    ProviderName("OpenRouter"): ProviderEndpoint(
        name=ProviderName("OpenRouter"),
        base_url="https://openrouter.ai/api/v1",
        discovery_url="https://openrouter.ai/api/v1/models",
        probe_url="https://openrouter.ai/api/v1/models",
        requires_key_for_discovery=True,
        discovery_timeout_s=10.0,
        quirks=frozenset({"reasoning"}),
    ),
    ProviderName("LLM7"): ProviderEndpoint(
        name=ProviderName("LLM7"),
        base_url="https://api.llm7.io/v1",
        discovery_url="https://api.llm7.io/v1/models",
        probe_url="https://api.llm7.io/v1/models",
        # FIX 1.3: LLM7 allows anonymous model listing.
        requires_key_for_discovery=False,
        discovery_timeout_s=8.0,
    ),
    ProviderName("AionLabs"): ProviderEndpoint(
        name=ProviderName("AionLabs"),
        base_url="https://api.aionlabs.ai/v1",
        discovery_url="https://api.aionlabs.ai/v1/models",
        probe_url="https://api.aionlabs.ai/v1/models",
        requires_key_for_discovery=True,
        discovery_timeout_s=10.0,
    ),
    # ── Ollama ──────────────────────────────────────────────────────────
    # FIX 1.1: Previously discovery used localhost:11434 while the adapter
    # used ollama.com — a silent mismatch. Unified to cloud URL.
    # For local Ollama, override via CONDUIT__OLLAMA__BASE_URL env var.
    ProviderName("Ollama"): ProviderEndpoint(
        name=ProviderName("Ollama"),
        base_url="https://ollama.com/v1",
        discovery_url="https://ollama.com/v1/models",
        probe_url="https://ollama.com/v1/models",
        requires_key_for_discovery=False,
        discovery_timeout_s=5.0,
    ),
    # ── Non-OpenAI-compat adapters ──────────────────────────────────────
    ProviderName("Gemini"): ProviderEndpoint(
        name=ProviderName("Gemini"),
        base_url="",  # GeminiAdapter handles its own URL construction
        discovery_url="https://generativelanguage.googleapis.com/v1beta/models",
        probe_url="https://generativelanguage.googleapis.com/v1beta/models",
        requires_key_for_discovery=True,
        discovery_timeout_s=8.0,
        adapter_name="gemini",
    ),
    ProviderName("GeminiPro"): ProviderEndpoint(
        name=ProviderName("GeminiPro"),
        base_url="",
        discovery_url="https://generativelanguage.googleapis.com/v1beta/models",
        probe_url="https://generativelanguage.googleapis.com/v1beta/models",
        requires_key_for_discovery=True,
        discovery_timeout_s=8.0,
        adapter_name="gemini",
    ),
    ProviderName("Anthropic"): ProviderEndpoint(
        name=ProviderName("Anthropic"),
        base_url="",  # AnthropicAdapter handles its own URL construction
        # FIX 1.5: No public /models endpoint. Discovery is None.
        # Models come exclusively from static keyed_models in providers.yaml.
        discovery_url=None,
        probe_url="https://api.anthropic.com/v1/messages",
        requires_key_for_discovery=True,
        adapter_name="anthropic",
    ),
    # ── Retired / special ───────────────────────────────────────────────
    ProviderName("GitHub"): ProviderEndpoint(
        name=ProviderName("GitHub"),
        base_url="https://models.inference.ai.azure.com",
        # GitHub Models officially retired July 30, 2026.
        discovery_url=None,
        probe_url="https://models.inference.ai.azure.com/models",
        requires_key_for_discovery=True,
    ),
}


# ---------------------------------------------------------------------------
# Lookup helpers
# ---------------------------------------------------------------------------


def get_endpoint(provider: ProviderName) -> ProviderEndpoint | None:
    """O(1) lookup. Returns None for unknown providers."""
    return PROVIDER_ENDPOINTS.get(provider)


def iter_openai_compat_endpoints() -> list[ProviderEndpoint]:
    """All endpoints that use the OpenAI-compatible adapter."""
    return [
        ep
        for ep in PROVIDER_ENDPOINTS.values()
        if ep.adapter_name == "openai_compat" and ep.base_url
    ]
