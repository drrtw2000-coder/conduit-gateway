"""Conservative fallback tokenizer."""

from __future__ import annotations

from kernel.identity import ModelName
from kernel.types import CanonicalRequest, ResponseFormatJsonSchema

__all__ = ["FallbackTokenizer"]


class FallbackTokenizer:
    name = "fallback_tokenizer"

    def count(self, request: CanonicalRequest, model: ModelName) -> int:
        del model
        chars = request.char_count()
        for tool in request.tools:
            chars += len(tool.name) + len(tool.description) + len(tool.parameters_json)
        if isinstance(request.response_format, ResponseFormatJsonSchema):
            chars += len(request.response_format.schema_json)
        return max(1, chars // 2 + 50)
