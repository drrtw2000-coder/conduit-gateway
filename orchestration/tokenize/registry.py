"""Tokenizer registry."""

from __future__ import annotations

from orchestration.tokenize.anthropic_tokenizer import AnthropicTokenizer
from orchestration.tokenize.fallback_tokenizer import FallbackTokenizer
from orchestration.tokenize.gemini_tokenizer import GeminiTokenizer
from orchestration.tokenize.openai_tokenizer import OpenAITokenizer
from orchestration.tokenize.protocol import Tokenizer

__all__ = ["TokenizerRegistry"]


class TokenizerRegistry:
    """Maps adapter_name to Tokenizer."""

    def __init__(self) -> None:
        self._tokenizers: dict[str, Tokenizer] = {
            "openai_compat": OpenAITokenizer(),
            "anthropic": AnthropicTokenizer(),
            "gemini": GeminiTokenizer(),
        }
        self._fallback: Tokenizer = FallbackTokenizer()

    def get(self, adapter_name: str) -> Tokenizer:
        return self._tokenizers.get(adapter_name, self._fallback)
