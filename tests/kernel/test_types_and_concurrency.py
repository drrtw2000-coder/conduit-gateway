import asyncio

import pytest

from kernel.clock import Monotonic, WallTime, deadline_in, duration
from kernel.concurrency import (
    BoundedAsyncQueue,
    FairSemaphore,
    OverflowPolicy,
    QueueClosed,
    RingBuffer,
    TaskGroup,
)
from kernel.identity import ModelName, ProviderName, RequestId, RouteKey, SessionId, TenantId
from kernel.types import (
    BetaPosterior,
    CanonicalRequest,
    Capability,
    CircuitState,
    CircuitStatus,
    Content,
    CostModel,
    ImagePart,
    Message,
    NormalizedChunk,
    NormalizedResponse,
    Outcome,
    ResponseFormatJsonSchema,
    ResponseFormatText,
    Route,
    RouteState,
    SamplingParams,
    Tool,
    ToolChoiceNone,
    ToolResultPart,
    ToolUsePart,
    WorkloadClass,
)


def test_queue_rejects_invalid_capacity() -> None:
    with pytest.raises(ValueError):
        BoundedAsyncQueue[int](capacity=0)


async def test_queue_drop_newest_async_put() -> None:
    q: BoundedAsyncQueue[int] = BoundedAsyncQueue(capacity=1, policy=OverflowPolicy.DROP_NEWEST)
    await q.put(1)
    await q.put(2)
    assert q.size == 1
    assert await q.get() == 1


async def test_queue_drop_oldest_async_put() -> None:
    q: BoundedAsyncQueue[int] = BoundedAsyncQueue(capacity=1, policy=OverflowPolicy.DROP_OLDEST)
    await q.put(1)
    await q.put(2)
    assert await q.get() == 2


async def test_queue_close_wakes_getter() -> None:
    q: BoundedAsyncQueue[int] = BoundedAsyncQueue(capacity=1)

    async def getter() -> None:
        with pytest.raises(QueueClosed):
            await q.get()

    task = asyncio.create_task(getter())
    await asyncio.sleep(0.01)
    q.close()
    await task


async def test_queue_get_with_deadline_times_out() -> None:
    q: BoundedAsyncQueue[int] = BoundedAsyncQueue(capacity=1)
    deadline = deadline_in(duration(0.01))
    with pytest.raises(TimeoutError):
        await q.get_with_deadline(deadline)


def test_ring_buffer_rejects_invalid_capacity() -> None:
    with pytest.raises(ValueError):
        RingBuffer[int](capacity=0)


def test_ring_buffer_capacity() -> None:
    rb = RingBuffer[int](capacity=2)
    assert rb.capacity == 2


async def test_fair_semaphore_rejects_invalid_capacity() -> None:
    with pytest.raises(ValueError):
        FairSemaphore(capacity=0)


async def test_fair_semaphore_available_and_release_error() -> None:
    sem = FairSemaphore(capacity=1)
    assert sem.available == 1
    with pytest.raises(RuntimeError):
        sem.release()


async def test_fair_semaphore_resize_rejects_invalid_capacity() -> None:
    sem = FairSemaphore(capacity=1)
    with pytest.raises(ValueError):
        sem.resize(0)


async def test_task_group_without_cancel_on_error_collects_errors() -> None:
    async def bad() -> None:
        raise RuntimeError("boom")

    async def good() -> None:
        await asyncio.sleep(0.01)

    async with TaskGroup(cancel_on_error=False, raise_first=False) as tg:
        tg.spawn(good(), name="g")
        tg.spawn(bad(), name="b")

    assert len(tg.errors) == 1


async def test_task_group_suppresses_first_error() -> None:
    async def bad() -> None:
        raise RuntimeError("boom")

    async with TaskGroup(raise_first=False) as tg:
        tg.spawn(bad(), name="b")

    assert len(tg.errors) == 1


async def test_task_group_cancels_when_context_raises() -> None:
    cancelled: list[str] = []

    started = asyncio.Event()

    async def slow() -> None:
        started.set()
        try:
            await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            cancelled.append("slow")
            raise

    with pytest.raises(RuntimeError):
        async with TaskGroup() as tg:
            tg.spawn(slow(), name="slow")
            await started.wait()
            raise RuntimeError("context")

    await asyncio.sleep(0)
    assert cancelled == ["slow"]


def test_capability_parse_string_and_unknown() -> None:
    assert Capability.parse("CHAT, streaming").names() == ["CHAT", "STREAMING"]
    with pytest.raises(ValueError):
        Capability.parse("NOPE")


def test_content_helpers() -> None:
    content = Content.text("hello")
    assert content.text_only() == "hello"
    assert content.char_count() == 5
    assert not content.has_images()
    assert not content.has_tool_uses()
    assert not content.has_tool_results()


def test_multimodal_content_and_request_shape() -> None:
    image = ImagePart(mime="image/png", data="url", detail="high")
    tool_use = ToolUsePart(id="call_1", name="lookup", arguments="{}")
    tool_result = ToolResultPart(tool_use_id="call_1", text="ok", is_error=True)

    multimodal = Content((image, tool_use, tool_result))
    assert image.approx_tokens() == 765
    assert multimodal.has_images()
    assert multimodal.has_tool_uses()
    assert multimodal.has_tool_results()
    assert multimodal.char_count() == 0
    assert Content.empty().is_empty

    schema = ResponseFormatJsonSchema(name="obj", schema_json="{}", strict=True)
    assert len(schema.schema_hash) == 16

    req = CanonicalRequest(
        id=RequestId("rid"),
        tenant=TenantId("tenant"),
        session=SessionId("session"),
        received_at=Monotonic(0.0),
        deadline=Monotonic(1.0),
        system=Content.text("system"),
        messages=(Message(role="user", content=Content.text("user")),),
        tools=(),
        tool_choice=ToolChoiceNone(),
        response_format=ResponseFormatText(),
        sampling=SamplingParams(max_tokens=8),
        stream=False,
        requested_model=None,
        requested_provider=None,
    )
    assert req.char_count() == 10


def test_tool_hash_and_cost_model() -> None:
    tool = Tool(name="x", description="d", parameters_json='{"type":"object"}')
    assert len(tool.parameters_hash) == 16

    cost = CostModel(input_per_1m_usd=1.0, output_per_1m_usd=2.0)
    assert cost.estimate(1_000_000, 500_000) == 2.0
    assert CostModel.free().estimate(1, 1) == 0.0


def test_route_supports_and_sampling_defaults() -> None:
    sampling = SamplingParams(max_tokens=10)
    assert sampling.temperature == 1.0
    assert sampling.top_p is None
    assert sampling.stop == ()

    route = Route(
        key=RouteKey("openai/gpt"),
        provider=ProviderName("openai"),
        model=ModelName("gpt"),
        capabilities=Capability.CHAT | Capability.STREAMING,
        advertised_context=100,
        honest_context=80,
        adapter_name="openai",
        iq_curated=90,
        cost=CostModel.free(),
    )
    assert route.supports(Capability.CHAT)
    assert not route.supports(Capability.TOOLS)


def test_beta_posterior_and_route_state() -> None:
    posterior = BetaPosterior.prior()
    assert posterior.mean == pytest.approx(1 / 3)
    assert posterior.updated(True).mean > posterior.mean
    assert posterior.updated(False).mean < posterior.mean
    assert posterior.decayed(0.5).mean == pytest.approx(posterior.mean)

    state = RouteState(
        circuit=CircuitStatus(CircuitState.CLOSED, None, None, 0, None),
        success_posterior=posterior,
        latency_ewma_s=0.1,
        latency_p95_s=0.2,
        last_event_at=None,
        iq_observed=None,
        iq_variance=None,
        workload_iq={},
        consecutive_failures=0,
    )
    assert state.consecutive_failures == 0


def test_normalized_response_and_outcome() -> None:
    chunk = NormalizedChunk(content_delta="x", finish_reason="stop")
    assert chunk.content_delta == "x"

    response = NormalizedResponse(
        content=Content.text("x"),
        finish_reason="stop",
        prompt_tokens=1,
        completion_tokens=1,
        served_route=RouteKey("openai/gpt"),
        served_at=WallTime(1.0),
        latency_s=0.1,
        cost_usd=0.01,
    )
    assert response.cost_usd == 0.01

    outcome = Outcome(
        request_id=RequestId("rid"),
        tenant=TenantId("tenant"),
        route=RouteKey("openai/gpt"),
        workload=WorkloadClass.CHAT,
        succeeded=True,
        error_class=None,
        latency_s=0.1,
        prompt_tokens=1,
        completion_tokens=1,
        cost_usd=0.01,
        at=Monotonic(1.0),
    )
    assert outcome.error_class is None


def test_message_and_response_format() -> None:
    message = Message(role="user", content=Content.empty())
    assert message.role == "user"
    assert ResponseFormatText().__class__.__name__ == "ResponseFormatText"
