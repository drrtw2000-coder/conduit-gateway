"""OpenAI-compatible tokenizer."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Final

from kernel.identity import ModelName
from kernel.types import (
    CanonicalRequest,
    ImagePart,
    Message,
    ResponseFormatJsonSchema,
    TextPart,
    ToolResultPart,
    ToolUsePart,
)

__all__ = ["OpenAITokenizer"]

_ENCODING_BY_FAMILY: Final[dict[str, str]] = {
    "gpt-4o": "o200k_base",
    "gpt-4-turbo": "cl100k_base",
    "gpt-4": "cl100k_base",
    "gpt-3.5": "cl100k_base",
    "o1": "o200k_base",
    "o3": "o200k_base",
}
_DEFAULT_ENCODING: Final[str] = "cl100k_base"
_MSG_OVERHEAD: Final[int] = 4
_REPLY_PRIMER: Final[int] = 3

try:
    import tiktoken
except ImportError:  # pragma: no cover - exercised only without optional dependency
    tiktoken = None  # type: ignore[assignment]


@lru_cache(maxsize=8)
def _get_encoding(name: str) -> Any:
    if tiktoken is None:
        return None
    return tiktoken.get_encoding(name)


def _pick_encoding(model: str) -> str:
    low = model.lower()
    for prefix, encoding in _ENCODING_BY_FAMILY.items():
        if prefix in low:
            return encoding
    return _DEFAULT_ENCODING


def _encode_length(value: str, encoder: Any) -> int:
    if encoder is None:
        return max(1, len(value))
    return len(encoder.encode(value))


class OpenAITokenizer:
    name = "openai_tokenizer"

    def count(self, request: CanonicalRequest, model: ModelName) -> int:
        encoder = _get_encoding(_pick_encoding(str(model)))
        total = 0

        if not request.system.is_empty:
            total += _MSG_OVERHEAD
            total += self._count_content(request.system.text_only(), encoder)

        for message in request.messages:
            total += _MSG_OVERHEAD
            total += self._count_message(message, encoder)

        for tool in request.tools:
            total += _encode_length(tool.name, encoder)
            total += _encode_length(tool.description, encoder)
            total += _encode_length(tool.parameters_json, encoder)
            total += 10

        if isinstance(request.response_format, ResponseFormatJsonSchema):
            total += _encode_length(request.response_format.schema_json, encoder)
            total += 20

        total += _REPLY_PRIMER
        return total

    def _count_message(self, message: Message, encoder: Any) -> int:
        total = _encode_length(message.role, encoder)
        for part in message.content.parts:
            if isinstance(part, TextPart):
                total += _encode_length(part.text, encoder)
            elif isinstance(part, ImagePart):
                total += part.approx_tokens()
            elif isinstance(part, ToolUsePart):
                total += _encode_length(part.name, encoder)
                total += _encode_length(part.arguments, encoder)
                total += 10
            elif isinstance(part, ToolResultPart):
                total += _encode_length(part.text, encoder)
                total += 5
        return total

    def _count_content(self, text: str, encoder: Any) -> int:
        return _encode_length(text, encoder)
