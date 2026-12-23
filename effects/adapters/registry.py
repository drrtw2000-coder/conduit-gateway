"""Adapter registry."""

from __future__ import annotations

from effects.adapters.anthropic import AnthropicAdapter
from effects.adapters.gemini import GeminiAdapter
from effects.adapters.openai_compat import OpenAICompatAdapter, OpenAICompatConfig
from effects.adapters.protocol import ProviderAdapter
from ops.http_client import HTTPClient
from state.rates import InMemoryRateLimiter

__all__ = ["AdapterRegistry"]


class AdapterRegistry:
    """Owns adapter instances, looked up by adapter_name."""

    def __init__(
        self,
        http: HTTPClient,
        openai_compat_providers: dict[str, OpenAICompatConfig],
        rate_limiter: InMemoryRateLimiter | None = None,
    ) -> None:
        self._adapters: dict[str, ProviderAdapter] = {
            "openai_compat": OpenAICompatAdapter(http, openai_compat_providers, rate_limiter),
            "anthropic": AnthropicAdapter(http, rate_limiter),
            "gemini": GeminiAdapter(http, rate_limiter),
        }

    def get(self, name: str) -> ProviderAdapter:
        try:
            return self._adapters[name]
        except KeyError as exc:
            raise KeyError(f"unknown adapter {name!r}; known: {sorted(self._adapters)}") from exc

    def has(self, name: str) -> bool:
        return name in self._adapters

    def names(self) -> list[str]:
        return list(self._adapters)
