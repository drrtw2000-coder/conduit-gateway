"""Tokenizer tests."""

from __future__ import annotations

from kernel.identity import ModelName
from kernel.types import (
    CanonicalRequest,
    Content,
    ImagePart,
    Message,
    ResponseFormatJsonSchema,
    SamplingParams,
    TextPart,
    Tool,
    ToolChoiceAuto,
    WorkloadClass,
)
from orchestration.tokenize.anthropic_tokenizer import AnthropicTokenizer
from orchestration.tokenize.fallback_tokenizer import FallbackTokenizer
from orchestration.tokenize.gemini_tokenizer import GeminiTokenizer
from orchestration.tokenize.openai_tokenizer import OpenAITokenizer
from orchestration.tokenize.registry import TokenizerRegistry
from tests.adapters.helpers import make_request, make_route


def _canonical() -> CanonicalRequest:
    request = make_request(make_route())
    canonical = request.canonical
    return canonical.__class__(
        id=canonical.id,
        tenant=canonical.tenant,
        session=canonical.session,
        received_at=canonical.received_at,
        deadline=canonical.deadline,
        system=Content.text("system"),
        messages=(
            Message(
                role="user",
                content=Content((TextPart("hello"), ImagePart("image/png", "url", "high"))),
            ),
        ),
        tools=(
            Tool(name="lookup", description="lookup things", parameters_json='{"type":"object"}'),
        ),
        tool_choice=ToolChoiceAuto(),
        response_format=ResponseFormatJsonSchema(name="obj", schema_json='{"type":"object"}'),
        sampling=SamplingParams(max_tokens=16, temperature=0.0),
        stream=False,
        requested_model=canonical.requested_model,
        requested_provider=canonical.requested_provider,
        workload=WorkloadClass.CHAT,
    )


def test_openai_tokenizer_counts_text_and_images() -> None:
    tokens = OpenAITokenizer().count(_canonical(), ModelName("gpt-4o"))
    assert tokens > 0


def test_anthropic_tokenizer_counts_code_more_dense() -> None:
    base = _canonical()
    prose = AnthropicTokenizer().count(
        base.__class__(
            id=base.id,
            tenant=base.tenant,
            session=base.session,
            received_at=base.received_at,
            deadline=base.deadline,
            system=base.system,
            messages=(Message(role="user", content=Content.text("hello world")),),
            tools=(),
            tool_choice=base.tool_choice,
            response_format=base.response_format,
            sampling=base.sampling,
            stream=False,
            requested_model=base.requested_model,
            requested_provider=base.requested_provider,
        ),
        ModelName("claude-3-5-sonnet-latest"),
    )
    code = AnthropicTokenizer().count(
        base.__class__(
            id=base.id,
            tenant=base.tenant,
            session=base.session,
            received_at=base.received_at,
            deadline=base.deadline,
            system=base.system,
            messages=(
                Message(
                    role="user",
                    content=Content.text("```python\nvalue = 1\nassert value == 1\n```"),
                ),
            ),
            tools=(),
            tool_choice=base.tool_choice,
            response_format=base.response_format,
            sampling=base.sampling,
            stream=False,
            requested_model=base.requested_model,
            requested_provider=base.requested_provider,
        ),
        ModelName("claude-3-5-sonnet-latest"),
    )
    assert code > prose


def test_gemini_tokenizer_counts_response_schema() -> None:
    tokens = GeminiTokenizer().count(_canonical(), ModelName("gemini-2.5-pro"))
    assert tokens > 0


def test_fallback_tokenizer_overestimates_character_baseline() -> None:
    tokens = FallbackTokenizer().count(_canonical(), ModelName("unknown"))
    assert tokens >= _canonical().char_count() // 2 + 50


def test_tokenizer_registry_falls_back_for_unknown_adapter() -> None:
    registry = TokenizerRegistry()
    assert registry.get("unknown").name == "fallback_tokenizer"
