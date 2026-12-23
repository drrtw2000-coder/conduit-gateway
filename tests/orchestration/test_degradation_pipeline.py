"""Unit tests for orchestration/degradation/pipeline.py.

Covers plan selection (none/prompted_json/prompted_tool/prompted_both),
the request pre-rewrite, and the response post-repair (JSON extraction,
schema validation, tool-call parsing, and the degrade-failure error
classes). Uses the shared harness builders for request/route construction."""

from __future__ import annotations

import pytest

from kernel.clock import now_wall
from kernel.errors import ClassifiedError, ErrorClass
from kernel.identity import RouteKey
from kernel.types import (
    Capability,
    Content,
    NormalizedResponse,
    ResponseFormatText,
    Tool,
    ToolChoiceAuto,
    ToolChoiceRequired,
)
from orchestration.degradation.pipeline import (
    DegradationPipeline,
    DegradationPlan,
)
from tests.orchestration.harness import make_request, make_route


def _resp(text: str, finish: str = "stop") -> NormalizedResponse:
    return NormalizedResponse(
        content=Content.text(text),
        finish_reason=finish,
        prompt_tokens=0,
        completion_tokens=0,
        served_route=RouteKey("x/y"),
        served_at=now_wall(),
        latency_s=0.0,
        cost_usd=0.0,
    )


# ---------------------------------------------------------------------------
# Plan selection
# ---------------------------------------------------------------------------


def test_plan_none_when_route_supports_everything():
    pipe = DegradationPipeline()
    req = make_request("hi", json_object=True)
    route = make_route("A", "m1")  # default caps include JSON_MODE + TOOLS
    plan = pipe._plan_for_route(req, route)
    assert plan.kind == "none"


def test_plan_prompted_json_when_route_lacks_json_mode():
    pipe = DegradationPipeline()
    req = make_request("hi", json_object=True)
    route = make_route("A", "m1", caps=Capability.CHAT | Capability.STREAMING)
    plan = pipe._plan_for_route(req, route)
    assert plan.kind == "prompted_json"


def test_plan_prompted_tool_when_route_lacks_tools():
    pipe = DegradationPipeline()
    req = make_request("hi")
    req = _with_tools(req)
    route = make_route("A", "m1", caps=Capability.CHAT | Capability.STREAMING)
    plan = pipe._plan_for_route(req, route)
    assert plan.kind == "prompted_tool"


def test_plan_prompted_both_when_route_lacks_both():
    pipe = DegradationPipeline()
    req = make_request("hi", json_object=True)
    req = _with_tools(req)
    route = make_route("A", "m1", caps=Capability.CHAT | Capability.STREAMING)
    plan = pipe._plan_for_route(req, route)
    assert plan.kind == "prompted_both"


def test_plans_for_maps_each_candidate():
    pipe = DegradationPipeline()
    req = make_request("hi", json_object=True)
    r1 = make_route("A", "m1")
    r2 = make_route("B", "m2", caps=Capability.CHAT | Capability.STREAMING)
    sel = _selection([r1, r2])
    plans = pipe.plans_for(req, sel)
    assert plans[r1.key].kind == "none"
    assert plans[r2.key].kind == "prompted_json"


# ---------------------------------------------------------------------------
# Request pre-rewrite
# ---------------------------------------------------------------------------


def test_pre_request_none_is_identity():
    plan = DegradationPlan(kind="none")
    req = make_request("hi")
    assert plan.pre_request(req) is req


def test_pre_request_json_strips_format_and_nudges_system():
    plan = DegradationPlan(kind="prompted_json")
    req = make_request("hi", json_object=True)
    out = plan.pre_request(req)
    assert isinstance(out.response_format, ResponseFormatText)
    assert "JSON" in out.system.text_only()


def test_pre_request_tool_strips_tools_and_nudges_system():
    plan = DegradationPlan(kind="prompted_tool")
    req = _with_tools(make_request("hi"))
    out = plan.pre_request(req)
    assert out.tools == ()
    assert "tools" in out.system.text_only().lower()


# ---------------------------------------------------------------------------
# Response post-repair
# ---------------------------------------------------------------------------


def test_post_response_none_is_identity():
    plan = DegradationPlan(kind="none")
    resp = _resp("plain text")
    assert plan.post_response(resp, make_request("hi")) is resp


def test_post_json_repairs_fenced_json_to_clean_json():
    plan = DegradationPlan(kind="prompted_json")
    resp = _resp('```json\n{"answer": 42}\n```')
    out = plan.post_response(resp, make_request("hi", json_object=True))
    assert '"answer"' in out.content.text_only()
    assert "```" not in out.content.text_only()


def test_post_json_raises_on_unparseable():
    plan = DegradationPlan(kind="prompted_json")
    resp = _resp("not json at all")
    with pytest.raises(ClassifiedError) as exc:
        plan.post_response(resp, make_request("hi", json_object=True))
    assert exc.value.cls == ErrorClass.JSON_VIOLATED


def test_post_json_schema_invalid_raises_schema_error():
    plan = DegradationPlan(kind="prompted_json")
    schema_req = make_request("hi", json_schema=True)
    resp = _resp('{"wrong": 1}')  # missing required "answer"
    with pytest.raises(ClassifiedError) as exc:
        plan.post_response(resp, schema_req)
    assert exc.value.cls == ErrorClass.SCHEMA_INVALID


def test_post_tool_parses_tool_calls_from_text():
    plan = DegradationPlan(kind="prompted_tool")
    text = '{"tool_calls": [{"name": "echo", "arguments": {"x": 1}}]}'
    resp = _resp(text)
    out = plan.post_response(resp, _with_tools(make_request("hi")))
    assert out.finish_reason == "tool_calls"
    assert out.content.parts and out.content.parts[0].name == "echo"


def test_post_tool_required_but_missing_raises():
    plan = DegradationPlan(kind="prompted_tool")
    resp = _resp("no tool calls here")
    req = _with_tools(make_request("hi"))
    req = req.__class__(**{**_as_dict(req), "tool_choice": ToolChoiceRequired()})
    with pytest.raises(ClassifiedError) as exc:
        plan.post_response(resp, req)
    assert exc.value.cls == ErrorClass.TOOL_UNSUPPORTED


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _with_tools(req):

    tool = Tool(name="echo", description="echo", parameters_json='{"type":"object"}')
    return req.__class__(
        **{
            **_as_dict(req),
            "tools": (tool,),
            "tool_choice": ToolChoiceAuto(),
        }
    )


def _as_dict(req) -> dict:
    return {f: getattr(req, f) for f in req.__dataclass_fields__}


def _selection(routes):
    from brain.scoring.scorer import ScoredCandidate
    from brain.selector import Selection
    from kernel.types import BetaPosterior, CircuitState, CircuitStatus, RouteSnapshot, RouteState

    cands = []
    for r in routes:
        snap = RouteSnapshot(
            route=r,
            state=RouteState(
                circuit=CircuitStatus(
                    state=CircuitState.CLOSED,
                    open_until=None,
                    reason=None,
                    consecutive_opens=0,
                    last_close_attempt=None,
                ),
                success_posterior=BetaPosterior.prior(),
                latency_ewma_s=0.1,
                latency_p95_s=0.2,
                last_event_at=None,
                iq_observed=80.0,
                iq_variance=None,
                workload_iq={},
                consecutive_failures=0,
            ),
        )
        cands.append(ScoredCandidate(snapshot=snap, score=1.0, features=None))
    return Selection(candidates=tuple(cands), state_version=1)
