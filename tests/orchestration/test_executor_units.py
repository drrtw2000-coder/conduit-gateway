"""
Unit/integration tests for the Executor serving paths.

Uses the shared FakeAdapter-based Harness. Covers solo, hedged,
streaming, degradation (JSON repair), and error-recording code paths.
"""

from __future__ import annotations

import json

import pytest

from kernel.errors import ClassifiedError, ErrorClass, GatewayError
from kernel.types import Capability, NormalizedChunk, ToolUsePart, WorkloadClass
from tests.orchestration.fakes import _Script
from tests.orchestration.harness import make_request, make_route, make_selection


async def test_solo_returns_content(harness):
    route = make_route("A", "m1")
    harness.add_route(route)
    harness.fake_adapter.script(
        route.key,
        _Script(
            chunks=[
                NormalizedChunk(content_delta="hello world", finish_reason="stop"),
            ]
        ),
    )
    result = await harness.lifecycle.serve(make_request("hi"))
    assert result.response.content.text_only() == "hello world"
    assert result.response.content is not None
    assert len(result.attempts) == 1
    assert result.attempts[0].succeeded


async def test_hedged_path_returns_response(harness):
    primary = make_route("A", "m1")
    hedge = make_route("B", "m2")
    harness.add_route(primary)
    harness.add_route(hedge)
    harness.fake_adapter.script(
        primary.key,
        _Script(
            chunks=[
                NormalizedChunk(content_delta="primary arm", finish_reason="stop"),
            ]
        ),
    )
    harness.fake_adapter.script(
        hedge.key,
        _Script(
            chunks=[
                NormalizedChunk(content_delta="hedge arm", finish_reason="stop"),
            ]
        ),
    )
    result = await harness.lifecycle.serve(make_request("hi"))
    text = result.response.content.text_only()
    assert text in ("primary arm", "hedge arm")
    assert len(result.attempts) >= 1


async def test_streaming_yields_chunks_and_final_content(harness):
    route = make_route("A", "m1")
    harness.add_route(route)
    harness.fake_adapter.script(
        route.key,
        _Script(
            chunks=[
                NormalizedChunk(content_delta="chunk one "),
                NormalizedChunk(content_delta="chunk two"),
                NormalizedChunk(finish_reason="stop"),
            ]
        ),
    )
    result = await harness.lifecycle.serve_stream(make_request("hi", stream=True))
    seen: list[str] = []
    async for chunk in result.chunks:
        if chunk.content_delta:
            seen.append(chunk.content_delta)
    final = await result.finalize.get()
    assert final.response.content.text_only() == "chunk one chunk two"
    assert "".join(seen) == "chunk one chunk two"


async def test_degradation_json_plan_repairs_response(harness):
    # Route lacking JSON_MODE capability -> prompted_json degradation plan.
    # The brain's capability filter would reject such a route for a
    # json_object request, so we drive the Executor directly with a
    # hand-built Selection to exercise its plan.post_response() repair path.
    route = make_route("A", "m1", caps=Capability.CHAT | Capability.STREAMING)
    harness.add_route(route)
    harness.fake_adapter.script(
        route.key,
        _Script(
            chunks=[
                NormalizedChunk(
                    content_delta='Sure! Here is the answer: {"answer": "ok"}',
                    finish_reason="stop",
                ),
            ]
        ),
    )
    req = make_request("hi", json_object=True)
    selection = make_selection([route])
    response, attempts = await harness.lifecycle._executor.execute_sync(
        request=req,
        selection=selection,
        workload=WorkloadClass.CHAT,
    )
    text = response.content.text_only()
    assert "answer" in text
    parsed = json.loads(text)  # must be parseable JSON (repaired)
    assert parsed.get("answer") == "ok"


async def test_error_path_records_classified_error(harness):
    primary = make_route("A", "m1")
    hedge = make_route("B", "m2")
    harness.add_route(primary)
    harness.add_route(hedge)
    harness.fake_adapter.script(
        primary.key,
        _Script(
            error=ClassifiedError(ErrorClass.RATE_LIMITED, "x"),
        ),
    )
    harness.fake_adapter.script(
        hedge.key,
        _Script(
            chunks=[
                NormalizedChunk(content_delta="hedge rescued", finish_reason="stop"),
            ]
        ),
    )
    result = await harness.lifecycle.serve(make_request("hi"))
    assert result.response.content.text_only() == "hedge rescued"
    # Primary attempt recorded the classified error.
    assert result.attempts[0].succeeded is False
    assert result.attempts[0].error == ErrorClass.RATE_LIMITED


async def test_solo_primary_failure_raises_gateway_error(harness):
    route = make_route("A", "m1")
    harness.add_route(route)
    harness.fake_adapter.script(
        route.key,
        _Script(
            error=ClassifiedError(ErrorClass.UPSTREAM_5XX, "gone"),
        ),
    )
    with pytest.raises(GatewayError) as exc_info:
        await harness.lifecycle.serve(make_request("hi"))
    assert exc_info.value.status == 502
    assert exc_info.value.cause.cls == ErrorClass.UPSTREAM_5XX


# ---------------------------------------------------------------------------
# M5: token estimation when the provider does not report usage
# ---------------------------------------------------------------------------
def _spy_report(harness):
    """Monkey-patch budgets.report to capture the last call's kwargs."""
    captured: list[dict] = []
    original = harness.state.budgets.report

    def spy(*args, **kwargs):
        captured.append(kwargs)
        return original(*args, **kwargs)

    harness.state.budgets.report = spy  # type: ignore[assignment]
    return captured


async def test_estimate_when_provider_omits_usage(harness):
    """
    No usage chunk is emitted, but the response carries reasoning +
    tool-arg JSON + visible content. The budget report must reflect
    an estimated completion_tokens >= 1 (no silent zero-report).
    """
    route = make_route("A", "m1")
    harness.add_route(route)
    harness.fake_adapter.script(
        route.key,
        _Script(
            chunks=[
                NormalizedChunk(reasoning_delta="thinking... "),
                NormalizedChunk(
                    tool_use_deltas=[
                        ToolUsePart(id="c1", name="lookup", arguments='{"q":"x"}'),
                    ]
                ),
                NormalizedChunk(content_delta="answer", finish_reason="stop"),
            ]
        ),
    )
    captured = _spy_report(harness)
    result = await harness.lifecycle.serve(make_request("hi"))
    assert result.response is not None
    assert captured, "budgets.report was not called"
    last = captured[-1]
    assert last["completion_tokens"] >= 1
    # prompt_tokens may be 0 (no provider value, no estimation rule for prompt)
    assert last["succeeded"] is True


async def test_no_estimate_when_provider_reports_usage(harness):
    """
    With a usage chunk present, the reported completion_tokens is
    trusted exactly. The estimate must NOT run on top (no double-count).
    """
    route = make_route("A", "m1")
    harness.add_route(route)
    harness.fake_adapter.script(
        route.key,
        _Script(
            chunks=[
                NormalizedChunk(
                    content_delta="hi",
                    reasoning_delta="reasoning-but-should-not-bill-twice",
                    completion_tokens=42,
                    finish_reason="stop",
                ),
            ]
        ),
    )
    captured = _spy_report(harness)
    await harness.lifecycle.serve(make_request("hi"))
    last = captured[-1]
    assert last["completion_tokens"] == 42


async def test_estimate_ceiling_division(harness):
    """
    With 7 visible chars + 0 reasoning + 0 tool-arg chars the ceiling
    estimate is ceil(7/4) = 2. Asserts the -(-x//y) ceil-divide idiom
    in the executor fires the documented way.
    """
    route = make_route("A", "m1")
    harness.add_route(route)
    harness.fake_adapter.script(
        route.key,
        _Script(
            chunks=[
                NormalizedChunk(content_delta="1234567", finish_reason="stop"),
            ]
        ),
    )
    captured = _spy_report(harness)
    await harness.lifecycle.serve(make_request("hi"))
    last = captured[-1]
    assert last["completion_tokens"] == 2  # ceil(7/4)
