"""Test helpers for adapter fixtures."""

from __future__ import annotations

from effects.adapters.protocol import ProviderRequest
from kernel.clock import deadline_in, duration, now_mono
from kernel.identity import ModelName, ProviderName, RouteKey, new_request_id
from kernel.types import (
    CanonicalRequest,
    Capability,
    Content,
    CostModel,
    Message,
    ResponseFormatText,
    Route,
    SamplingParams,
    ToolChoiceAuto,
)

__all__ = ["make_request", "make_route"]


def make_route(
    provider: str = "Groq",
    model: str = "llama-3.3-70b",
    adapter_name: str = "openai_compat",
    capabilities: Capability = Capability.CHAT | Capability.STREAMING,
) -> Route:
    return Route(
        key=RouteKey(f"{provider}/{model}"),
        provider=ProviderName(provider),
        model=ModelName(model),
        capabilities=capabilities,
        advertised_context=32_000,
        honest_context=16_000,
        adapter_name=adapter_name,
        iq_curated=70,
        cost=CostModel(input_per_1m_usd=0.59, output_per_1m_usd=0.79),
    )


def make_request(route: Route, stream: bool = False) -> ProviderRequest:
    canonical = CanonicalRequest(
        id=new_request_id(),
        tenant="default",  # type: ignore[arg-type]
        session="s1",  # type: ignore[arg-type]
        received_at=now_mono(),
        deadline=deadline_in(duration(30.0)),
        system=Content.empty(),
        messages=(Message(role="user", content=Content.text("Say ok")),),
        tools=(),
        tool_choice=ToolChoiceAuto(),
        response_format=ResponseFormatText(),
        sampling=SamplingParams(max_tokens=16, temperature=0.0),
        stream=stream,
        requested_model=route.model,
        requested_provider=route.provider,
    )
    return ProviderRequest(
        canonical=canonical, route=route, deadline=canonical.deadline, stream=stream
    )
