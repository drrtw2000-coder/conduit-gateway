"""Tests for the degradation pipeline."""

from kernel.types import (
    Capability,
)
from orchestration.degradation.pipeline import DegradationPipeline, DegradationPlan
from tests.orchestration.harness import make_request, make_route, make_selection


def test_no_degradation_when_native_capable():
    p = DegradationPipeline()
    req = make_request("hi", json_object=True)
    route = make_route("A", "m1", caps=Capability.CHAT | Capability.JSON_MODE)
    plans = p.plans_for(req, make_selection([route]))
    assert plans[route.key].kind == "none"


def test_prompted_json_when_capability_missing():
    p = DegradationPipeline()
    req = make_request("hi", json_object=True)
    route = make_route("A", "m1", caps=Capability.CHAT)
    plans = p.plans_for(req, make_selection([route]))
    assert plans[route.key].kind == "prompted_json"


def test_post_response_extracts_json_from_fenced_block():
    plan = DegradationPlan(kind="prompted_json")
    req = make_request("hi", json_object=True)
    from kernel.clock import now_wall
    from kernel.identity import RouteKey
    from kernel.types import Content, NormalizedResponse, TextPart

    resp = NormalizedResponse(
        content=Content(parts=(TextPart(text='```json\n{"answer": "ok"}\n```'),)),
        finish_reason="stop",
        prompt_tokens=0,
        completion_tokens=0,
        served_route=RouteKey("A/m1"),
        served_at=now_wall(),
        latency_s=0.1,
        cost_usd=0.0,
    )
    out = plan.post_response(resp, req)
    assert out.content.text_only() == '{"answer": "ok"}'


def test_post_response_raises_on_unparsable():
    import pytest

    from kernel.errors import ClassifiedError, ErrorClass

    plan = DegradationPlan(kind="prompted_json")
    req = make_request("hi", json_object=True)
    from kernel.clock import now_wall
    from kernel.identity import RouteKey
    from kernel.types import Content, NormalizedResponse, TextPart

    resp = NormalizedResponse(
        content=Content(parts=(TextPart(text="not json at all"),)),
        finish_reason="stop",
        prompt_tokens=0,
        completion_tokens=0,
        served_route=RouteKey("A/m1"),
        served_at=now_wall(),
        latency_s=0.1,
        cost_usd=0.0,
    )
    with pytest.raises(ClassifiedError) as exc:
        plan.post_response(resp, req)
    assert exc.value.cls == ErrorClass.JSON_VIOLATED
