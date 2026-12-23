"""Anthropic tokenizer."""

from __future__ import annotations

import re
from typing import Final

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

__all__ = ["AnthropicTokenizer"]

_CODE_FENCE_RE: Final[re.Pattern[str]] = re.compile(r"```")


def _looks_like_code(text: str) -> bool:
    if len(_CODE_FENCE_RE.findall(text)) >= 2:
        return True
    if len(text) > 50:
        non_alpha = sum(1 for char in text if not char.isalnum() and not char.isspace())
        return non_alpha / len(text) > 0.18
    return False


def _chars_to_tokens(text: str) -> int:
    if not text:
        return 0
    coefficient = 2.6 if _looks_like_code(text) else 3.0
    return max(1, int(len(text) / coefficient))


class AnthropicTokenizer:
    name = "anthropic_tokenizer"

    def count(self, request: CanonicalRequest, model: ModelName) -> int:
        del model
        total = 0

        if not request.system.is_empty:
            total += _chars_to_tokens(request.system.text_only())
            total += 5

        for message in request.messages:
            total += self._count_message(message)
            total += 4

        for tool in request.tools:
            total += _chars_to_tokens(tool.name)
            total += _chars_to_tokens(tool.description)
            total += _chars_to_tokens(tool.parameters_json)
            total += 20

        if isinstance(request.response_format, ResponseFormatJsonSchema):
            total += _chars_to_tokens(request.response_format.schema_json)
            total += 30

        return total + 10

    def _count_message(self, message: Message) -> int:
        total = 0
        for part in message.content.parts:
            if isinstance(part, TextPart):
                total += _chars_to_tokens(part.text)
            elif isinstance(part, ImagePart):
                total += part.approx_tokens()
            elif isinstance(part, ToolUsePart):
                total += _chars_to_tokens(part.name)
                total += _chars_to_tokens(part.arguments)
                total += 15
            elif isinstance(part, ToolResultPart):
                total += _chars_to_tokens(part.text)
                total += 10
        return total
