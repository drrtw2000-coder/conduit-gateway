from __future__ import annotations


import httpx
import pytest

from effects.adapters.anthropic import AnthropicAdapter
from effects.adapters.gemini import GeminiAdapter
from effects.adapters.openai_compat import OpenAICompatAdapter, OpenAICompatConfig
from effects.adapters.protocol import Credentials
from kernel.errors import ErrorClass
from tests.adapters.fixture_framework import collect_chunks, load_fixture, make_http_client
from tests.adapters.helpers import make_request, make_route


def _response(status: int, body: str, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(
        status_code=status,
        headers=headers or {"content-type": "application/json"},
        content=body.encode(),
        request=httpx.Request("POST", "https://example.test/v1"),
    )


def _http_error(status: int, body: str) -> httpx.HTTPStatusError:
    return httpx.HTTPStatusError(
        "upstream failed",
        request=httpx.Request("POST", "https://example.test/v1"),
        response=_response(status, body),
    )


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (401, '{"error":{"type":"invalid_api_key","message":"bad key"}}', ErrorClass.AUTH_INVALID),
        (
            402,
            '{"error":{"type":"insufficient_quota","message":"pay"}}',
            ErrorClass.PAYMENT_REQUIRED,
        ),
        (403, '{"error":{"type":"billing","message":"no balance"}}', ErrorClass.PAYMENT_REQUIRED),
        (403, '{"error":{"type":"forbidden","message":"blocked"}}', ErrorClass.PROVIDER_BLOCKED),
        (404, '{"error":{"type":"not_found","message":"model gone"}}', ErrorClass.MODEL_GONE),
        (413, '{"error":{"type":"too large","message":"too long"}}', ErrorClass.CONTEXT_OVERFLOW),
        (429, '{"error":{"type":"quota_exhausted","message":"quota"}}', ErrorClass.AUTH_EXHAUSTED),
        (429, '{"error":{"type":"rate_limit","message":"slow down"}}', ErrorClass.RATE_LIMITED),
        (
            400,
            '{"error":{"type":"context_length_exceeded","message":"too long"}}',
            ErrorClass.CONTEXT_OVERFLOW,
        ),
        (
            400,
            '{"error":{"type":"tool_unsupported","message":"tools not supported"}}',
            ErrorClass.TOOL_UNSUPPORTED,
        ),
        (
            400,
            '{"error":{"type":"invalid_json_schema","message":"schema invalid"}}',
            ErrorClass.SCHEMA_INVALID,
        ),
        (400, '{"error":{"type":"bad","message":"bad request"}}', ErrorClass.BAD_REQUEST),
        (
            400,
            '{"error":{"message":"moonshot-ai/kimi-k2:free is not a valid model ID","code":400}}',
            ErrorClass.MODEL_GONE,
        ),
        (
            400,
            '{"error":{"type":"invalid_request_error","code":"model_unavailable","message":"Model \'qwen3-235b\' is currently unavailable."}}',
            ErrorClass.MODEL_GONE,
        ),
        (
            400,
            '{"error":{"code":"unsupported_model_feature","message":"Model \'gemini-omni-flash\' does not support chat endpoints."}}',
            ErrorClass.MODEL_GONE,
        ),
        (502, '{"error":{"type":"bad_gateway","message":"upstream"}}', ErrorClass.UPSTREAM_5XX),
        (
            400,
            '{"error":{"type":"content_policy_violation","message":"content filter"}}',
            ErrorClass.CONTENT_FILTERED,
        ),
    ],
)
def test_openai_compat_classifies_http_errors(status: int, body: str, expected: ErrorClass) -> None:
    adapter = OpenAICompatAdapter(object(), {})  # type: ignore[arg-type]

    err = adapter._classify_http(_http_error(status, body))

    assert err.cls == expected


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (
            401,
            '{"error":{"type":"authentication_error","message":"bad key"}}',
            ErrorClass.AUTH_INVALID,
        ),
        (403, '{"error":{"type":"billing","message":"no credit"}}', ErrorClass.PAYMENT_REQUIRED),
        (403, '{"error":{"type":"forbidden","message":"blocked"}}', ErrorClass.PROVIDER_BLOCKED),
        (404, '{"error":{"type":"not_found_error","message":"model gone"}}', ErrorClass.MODEL_GONE),
        (
            429,
            '{"error":{"type":"rate_limit_error","message":"slow down"}}',
            ErrorClass.RATE_LIMITED,
        ),
        (
            503,
            '{"error":{"type":"overloaded_error","message":"overloaded"}}',
            ErrorClass.UPSTREAM_5XX,
        ),
        (
            413,
            '{"error":{"type":"prompt_too_long","message":"too long"}}',
            ErrorClass.CONTEXT_OVERFLOW,
        ),
        (
            400,
            '{"error":{"type":"tool_not_supported","message":"tools not"}}',
            ErrorClass.TOOL_UNSUPPORTED,
        ),
        (
            400,
            '{"error":{"type":"context_length","message":"too long"}}',
            ErrorClass.CONTEXT_OVERFLOW,
        ),
        (400, '{"error":{"type":"bad","message":"bad request"}}', ErrorClass.BAD_REQUEST),
        (500, '{"error":{"type":"server_error","message":"upstream"}}', ErrorClass.UPSTREAM_5XX),
        (
            400,
            '{"error":{"type":"content_policy_violation","message":"safety filter"}}',
            ErrorClass.CONTENT_FILTERED,
        ),
    ],
)
def test_anthropic_classifies_http_errors(status: int, body: str, expected: ErrorClass) -> None:
    adapter = AnthropicAdapter(object())  # type: ignore[arg-type]

    err = adapter._classify_http(_http_error(status, body))

    assert err.cls == expected


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (401, '{"error":{"message":"api key not valid"}}', ErrorClass.AUTH_INVALID),
        (403, '{"error":{"message":"billing disabled"}}', ErrorClass.PAYMENT_REQUIRED),
        (403, '{"error":{"message":"access blocked"}}', ErrorClass.PROVIDER_BLOCKED),
        (404, '{"error":{"message":"model not found"}}', ErrorClass.MODEL_GONE),
        (429, '{"error":{"message":"resource_exhausted"}}', ErrorClass.RATE_LIMITED),
        (400, '{"error":{"message":"prompt exceeds token budget"}}', ErrorClass.CONTEXT_OVERFLOW),
        (400, '{"error":{"message":"invalid response_schema"}}', ErrorClass.SCHEMA_INVALID),
        (400, '{"error":{"message":"bad request"}}', ErrorClass.BAD_REQUEST),
        (500, '{"error":{"message":"upstream"}}', ErrorClass.UPSTREAM_5XX),
        (400, '{"error":{"message":"safety blocked"}}', ErrorClass.CONTENT_FILTERED),
    ],
)
def test_gemini_classifies_http_errors(status: int, body: str, expected: ErrorClass) -> None:
    adapter = GeminiAdapter(object())  # type: ignore[arg-type]

    err = adapter._classify_http(_http_error(status, body))

    assert err.cls == expected


@pytest.mark.asyncio
async def test_openai_compat_stream_fixture_yields_delta_tool_and_finish() -> None:
    route = make_route()
    fixture = load_fixture("openai_compat_groq_stream_ok")
    adapter = OpenAICompatAdapter(
        make_http_client(fixture),
        {"Groq": OpenAICompatConfig(base_url="https://api.groq.com/openai/v1")},
    )

    chunks = await collect_chunks(
        adapter, make_request(route, stream=True), Credentials("test-key", 0)
    )

    assert chunks[0].content_delta == "hel"
    assert chunks[1].tool_use_deltas[0].name == "lookup"
    assert chunks[1].tool_use_deltas[0].arguments == '{"q":"x"}'
    assert chunks[-1].finish_reason == "stop"


@pytest.mark.asyncio
async def test_anthropic_stream_fixture_yields_prompt_text_and_finish() -> None:
    route = make_route(
        provider="Anthropic", model="claude-3-5-sonnet-latest", adapter_name="anthropic"
    )
    fixture = load_fixture("anthropic_claude_stream_tool_use")
    adapter = AnthropicAdapter(make_http_client(fixture))

    chunks = await collect_chunks(
        adapter, make_request(route, stream=True), Credentials("test-key", 0)
    )

    assert chunks[0].prompt_tokens == 10
    assert chunks[1].content_delta == "hello"
    assert chunks[-1].finish_reason == "tool_calls"
    assert chunks[-1].completion_tokens == 4


@pytest.mark.asyncio
async def test_gemini_stream_fixture_yields_text_tool_and_usage() -> None:
    route = make_route(provider="Gemini", model="gemini-2.5-pro", adapter_name="gemini")
    fixture = load_fixture("gemini_stream_tool_use")
    adapter = GeminiAdapter(make_http_client(fixture))

    chunks = await collect_chunks(
        adapter, make_request(route, stream=True), Credentials("test-key", 0)
    )

    assert chunks[0].content_delta == "hello"
    assert chunks[1].tool_use_deltas[0].name == "lookup"
    assert chunks[2].prompt_tokens == 12
    assert chunks[2].completion_tokens == 3
