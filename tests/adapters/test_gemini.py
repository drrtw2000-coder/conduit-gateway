"""Gemini adapter contract tests."""

from __future__ import annotations

from effects.adapters.gemini import GeminiAdapter
from effects.adapters.protocol import ProviderRequest
from kernel.identity import ModelName
from kernel.types import (
    Capability,
    ResponseFormatJsonSchema,
    Tool,
    ToolChoiceNamed,
)
from tests.adapters.helpers import make_request, make_route


def test_build_body_sanitizes_schema_and_safety_settings() -> None:
    route = make_route(provider="Gemini", model="gemini-2.5-pro", adapter_name="gemini")
    canonical = make_request(route).canonical
    schema = ResponseFormatJsonSchema(
        name="obj",
        schema_json='{"type":"object","additionalProperties":false,"$schema":"ignored"}',
    )
    canonical = canonical.__class__(
        id=canonical.id,
        tenant=canonical.tenant,
        session=canonical.session,
        received_at=canonical.received_at,
        deadline=canonical.deadline,
        system=canonical.system,
        messages=canonical.messages,
        tools=(Tool(name="lookup", description="lookup", parameters_json='{"type":"object"}'),),
        tool_choice=ToolChoiceNamed(name="lookup"),
        response_format=schema,
        sampling=canonical.sampling,
        stream=False,
        requested_model=canonical.requested_model,
        requested_provider=canonical.requested_provider,
    )
    request = ProviderRequest(
        canonical=canonical, route=route, deadline=canonical.deadline, stream=False
    )
    adapter = GeminiAdapter(object())  # type: ignore[arg-type]

    body = adapter._build_body(request)

    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert "$schema" not in body["generationConfig"]["responseSchema"]
    assert "additionalProperties" not in body["generationConfig"]["responseSchema"]
    assert body["toolConfig"]["functionCallingConfig"]["mode"] == "ANY"
    assert body["safetySettings"][0]["threshold"] == "BLOCK_NONE"


def test_capabilities_for_gemini() -> None:
    adapter = GeminiAdapter(object())  # type: ignore[arg-type]
    caps = adapter.capabilities_for(ModelName("gemini-2.5-pro"))

    assert Capability.JSON_SCHEMA in caps
    assert Capability.VISION in caps
    assert Capability.LONG_CONTEXT in caps
