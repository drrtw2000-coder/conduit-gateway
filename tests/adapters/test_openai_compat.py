"""OpenAI-compatible adapter contract tests."""

from __future__ import annotations

from dataclasses import replace

import pytest

from effects.adapters.openai_compat import OpenAICompatAdapter, OpenAICompatConfig
from effects.adapters.protocol import Credentials, ProviderRequest
from kernel.types import (
    Capability,
    ResponseFormatJsonSchema,
    Route,
    Tool,
    ToolChoiceNamed,
)
from tests.adapters.fixture_framework import collect_chunks, load_fixture, make_http_client
from tests.adapters.helpers import make_request, make_route


@pytest.mark.asyncio
async def test_sync_ok_fixture() -> None:
    route = make_route()
    fixture = load_fixture("openai_compat_groq_sync_ok")
    http = make_http_client(fixture)
    adapter = OpenAICompatAdapter(
        http, {"Groq": OpenAICompatConfig(base_url="https://api.groq.com/openai/v1")}
    )

    chunks = await collect_chunks(
        adapter, make_request(route), Credentials(api_key="test-key", key_index=0)
    )
    assert len(chunks) == 1
    assert chunks[0].content_delta == "ok"


@pytest.mark.asyncio
async def test_sync_ok() -> None:
    route = make_route()
    fixture = load_fixture("openai_compat_groq_sync_ok")
    http = make_http_client(fixture)
    adapter = OpenAICompatAdapter(
        http, {"Groq": OpenAICompatConfig(base_url="https://api.groq.com/openai/v1")}
    )

    chunks = await collect_chunks(
        adapter, make_request(route), Credentials(api_key="test-key", key_index=0)
    )
    assert len(chunks) == 1
    assert chunks[0].content_delta == "ok"
    assert chunks[0].finish_reason == "stop"
    assert chunks[0].prompt_tokens == 8
    assert chunks[0].completion_tokens == 1


def test_build_body_tool_choice_and_schema() -> None:
    route: Route = make_route()
    base_request = make_request(route)
    schema = ResponseFormatJsonSchema(name="obj", schema_json='{"type":"object"}', strict=True)
    canonical = replace(
        base_request.canonical,
        tools=(Tool(name="lookup", description="lookup", parameters_json='{"type":"object"}'),),
        tool_choice=ToolChoiceNamed(name="lookup"),
        response_format=schema,
    )
    request = ProviderRequest(
        canonical=canonical,
        route=route,
        deadline=base_request.deadline,
        stream=False,
    )
    cfg = OpenAICompatConfig(base_url="https://api.example.test")
    adapter = OpenAICompatAdapter(
        make_http_client(load_fixture("openai_compat_groq_sync_ok")), {"x": cfg}
    )
    body = adapter._build_body(request, cfg)

    assert body["tool_choice"] == {"type": "function", "function": {"name": "lookup"}}
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is True


def test_build_body_honors_quirks() -> None:
    route = make_route()
    base_request = make_request(route)
    cfg = OpenAICompatConfig(
        base_url="https://api.example.test",
        quirks=frozenset({"tool_choice_string_only", "json_object_only"}),
    )
    adapter = OpenAICompatAdapter(
        make_http_client(load_fixture("openai_compat_groq_sync_ok")), {"x": cfg}
    )
    canonical = replace(
        base_request.canonical,
        tools=(Tool(name="lookup", description="lookup", parameters_json='{"type":"object"}'),),
        tool_choice=ToolChoiceNamed(name="lookup"),
        response_format=ResponseFormatJsonSchema(name="obj", schema_json='{"type":"object"}'),
    )
    request = ProviderRequest(
        canonical=canonical, route=route, deadline=base_request.deadline, stream=False
    )

    body = adapter._build_body(request, cfg)

    assert body["tool_choice"] == "required"
    assert body["response_format"] == {"type": "json_object"}


def test_capabilities_for_unknown_model() -> None:
    adapter = OpenAICompatAdapter(make_http_client(load_fixture("openai_compat_groq_sync_ok")), {})
    assert adapter.capabilities_for("unknown/model") == Capability.NONE
