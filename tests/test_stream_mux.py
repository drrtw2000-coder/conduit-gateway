"""Think-filter correctness (incl. tag split across chunks) and wrap() reporting:
success, empty, and arena-bypass (arena must NOT report)."""

from __future__ import annotations

from kernel.clock import deadline_in, duration
from kernel.errors import ErrorClass
from kernel.identity import RequestId, RouteKey, TenantId
from kernel.types import NormalizedChunk
from orchestration.degradation import DegradationPlan
from orchestration.stream_mux import StreamMultiplexer, _ThinkFilter

from .conftest import FakeState, fake_lease, run, upstream_from

RK = RouteKey("Groq/llama-3.1-8b-instant")


def test_think_filter_basic():
    f = _ThinkFilter()
    assert f.feed("hello") == "hello"
    f2 = _ThinkFilter()
    assert f2.feed("<think>secret</think>world") == "world"


def test_think_filter_split_across_chunks():
    f = _ThinkFilter()
    a = f.feed("abc<thi")  # partial open tag buffered
    b = f.feed("nk>secret</think>xyz")
    assert a + b == "abcxyz"  # reasoning removed, visible text preserved


def test_think_filter_flush_inside_think_drops():
    f = _ThinkFilter()
    f.feed("visible<think>unterminated")
    assert f.flush() == ""  # unterminated think is not leaked


def _wrap(chunks, *, is_arena=False):
    state = FakeState()
    mux = StreamMultiplexer(DegradationPlan(kind="none"))
    dl = deadline_in(duration(30.0))

    async def drive():
        out = []
        async for c in mux.wrap(
            upstream_from(chunks),
            lease=fake_lease(),
            route_key=RK,
            state=state,
            deadline=dl,
            request_id=RequestId("r1"),
            tenant=TenantId("t"),
            workload=None,
            is_arena=is_arena,
        ):
            out.append(c)
        return out, state

    return run(drive())


def test_wrap_success_reports():
    out, state = _wrap(
        [
            NormalizedChunk(
                content_delta="hi", prompt_tokens=5, completion_tokens=2, finish_reason="stop"
            )
        ]
    )
    assert "".join(c.content_delta for c in out) == "hi"
    assert state.budgets.last["succeeded"] is True
    assert state.budgets.last["error"] is None


def test_wrap_empty_reports_empty_response():
    out, state = _wrap([])
    assert out == []
    assert state.budgets.last["succeeded"] is False
    assert state.budgets.last["error"] == ErrorClass.EMPTY_RESPONSE


def test_wrap_arena_does_not_report():
    out, state = _wrap([NormalizedChunk(content_delta="hi")], is_arena=True)
    assert "".join(c.content_delta for c in out) == "hi"
    assert state.budgets.calls == []  # arena must never touch budgets/circuits


# ---------------------------------------------------------------------------
# Reasoning channel tests
# ---------------------------------------------------------------------------


def test_think_filter_captures_reasoning():
    f = _ThinkFilter()
    assert f.feed("<think>secret</think>world") == "world"
    assert f.drain_reasoning() == "secret"
    assert f.drain_reasoning() == ""  # drained once


def test_think_filter_reasoning_split_across_chunks():
    f = _ThinkFilter()
    a = f.feed("hi<thi")
    b = f.feed("nk>deep</think>bye")
    assert a + b == "hibye"
    assert f.drain_reasoning() == "deep"


def _wrap_collect(chunks, *, is_arena=False):
    from .conftest import FakeState, fake_lease, run, upstream_from

    state = FakeState()
    mux = StreamMultiplexer(DegradationPlan(kind="none"))
    dl = deadline_in(duration(30.0))

    async def drive():
        out = []
        async for c in mux.wrap(
            upstream_from(chunks),
            lease=fake_lease(),
            route_key=RK,
            state=state,
            deadline=dl,
            request_id=RequestId("r"),
            tenant=TenantId("t"),
            workload=None,
            is_arena=is_arena,
        ):
            out.append(c)
        return out

    return run(drive())


def test_wrap_propagates_adapter_reasoning():
    out = _wrap_collect([NormalizedChunk(content_delta="hi", reasoning_delta="because")])
    assert "".join(c.content_delta for c in out) == "hi"
    assert "".join(c.reasoning_delta for c in out) == "because"


def test_wrap_extracts_think_to_reasoning():
    out = _wrap_collect([NormalizedChunk(content_delta="<think>plan</think>answer")])
    assert "".join(c.content_delta for c in out) == "answer"
    assert "".join(c.reasoning_delta for c in out) == "plan"
