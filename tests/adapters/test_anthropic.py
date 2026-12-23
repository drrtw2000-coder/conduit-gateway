"""Anthropic adapter contract tests."""

from __future__ import annotations

from effects.adapters.anthropic import AnthropicAdapter
from effects.adapters.protocol import ProviderRequest
from kernel.identity import ModelName
from kernel.types import (
    Capability,
    Content,
    Message,
    Route,
    SamplingParams,
    Tool,
    ToolChoiceRequired,
    ToolUsePart,
)
from tests.adapters.helpers import make_request, make_route


def _route_with_prompt_cache() -> Route:
    return make_route(
        provider="Anthropic",
        model="claude-3-5-sonnet-latest",
        adapter_name="anthropic",
        capabilities=Capability.CHAT | Capability.STREAMING | Capability.PROMPT_CACHE,
    )


def _request_with_tool_use(route: Route) -> ProviderRequest:
    canonical = make_request(route).canonical
    message = Message(
        role="assistant",
        content=Content((ToolUsePart(id="toolu_1", name="lookup", arguments='{"q":"x"}'),)),
    )
    return ProviderRequest(
        canonical=canonical.__class__(
            id=canonical.id,
            tenant=canonical.tenant,
            session=canonical.session,
            received_at=canonical.received_at,
            deadline=canonical.deadline,
            system=canonical.system,
            messages=(message,),
            tools=canonical.tools,
            tool_choice=canonical.tool_choice,
            response_format=canonical.response_format,
            sampling=canonical.sampling,
            stream=canonical.stream,
            requested_model=canonical.requested_model,
            requested_provider=canonical.requested_provider,
        ),
        route=route,
        deadline=canonical.deadline,
        stream=False,
    )


def test_build_body_excludes_temperature_when_top_p_explicit() -> None:
    route = make_route(
        provider="Anthropic", model="claude-3-5-sonnet-latest", adapter_name="anthropic"
    )
    canonical = make_request(route).canonical
    canonical = canonical.__class__(
        id=canonical.id,
        tenant=canonical.tenant,
        session=canonical.session,
        received_at=canonical.received_at,
        deadline=canonical.deadline,
        system=canonical.system,
        messages=canonical.messages,
        tools=canonical.tools,
        tool_choice=canonical.tool_choice,
        response_format=canonical.response_format,
        sampling=SamplingParams(max_tokens=16, temperature=1.0, top_p=0.9),
        stream=False,
        requested_model=canonical.requested_model,
        requested_provider=canonical.requested_provider,
    )
    request = ProviderRequest(
        canonical=canonical, route=route, deadline=canonical.deadline, stream=False
    )
    adapter = AnthropicAdapter(object())  # type: ignore[arg-type]

    body = adapter._build_body(request)

    assert "temperature" not in body
    assert body["top_p"] == 0.9


def test_build_body_tool_use_is_assistant_role() -> None:
    route = make_route(
        provider="Anthropic", model="claude-3-5-sonnet-latest", adapter_name="anthropic"
    )
    request = _request_with_tool_use(route)
    adapter = AnthropicAdapter(object())  # type: ignore[arg-type]

    body = adapter._build_body(request)

    assert body["messages"][0]["role"] == "assistant"
    assert body["messages"][0]["content"][0]["type"] == "tool_use"


def test_build_body_prompt_cache_blocks_and_headers() -> None:
    route = _route_with_prompt_cache()
    canonical = make_request(route).canonical
    tool = Tool(name="lookup", description="lookup", parameters_json='{"type":"object"}')
    canonical = canonical.__class__(
        id=canonical.id,
        tenant=canonical.tenant,
        session=canonical.session,
        received_at=canonical.received_at,
        deadline=canonical.deadline,
        system=Content.text("system"),
        messages=canonical.messages,
        tools=(tool,),
        tool_choice=ToolChoiceRequired(),
        response_format=canonical.response_format,
        sampling=canonical.sampling,
        stream=False,
        requested_model=canonical.requested_model,
        requested_provider=canonical.requested_provider,
    )
    request = ProviderRequest(
        canonical=canonical, route=route, deadline=canonical.deadline, stream=False
    )
    adapter = AnthropicAdapter(object())  # type: ignore[arg-type]

    body = adapter._build_body(request)
    headers = adapter._build_headers("key", request)

    assert headers["anthropic-beta"] == "prompt-caching-2024-07-31"
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert body["tools"][-1]["cache_control"] == {"type": "ephemeral"}


def test_capabilities_for_claude() -> None:
    adapter = AnthropicAdapter(object())  # type: ignore[arg-type]
    caps = adapter.capabilities_for(ModelName("claude-3-5-sonnet-latest"))

    assert Capability.PROMPT_CACHE in caps
    assert Capability.LONG_CONTEXT in caps
    assert Capability.TOOLS in caps
