"""OpenAI tools wire protocol — ingress, egress, multi-turn, tool_choice."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from edge.app import create_app
from edge.frontends.openai import (
    OpenAIWireError,
    _assistant_oai_message,
    _parse_assistant_tool_calls,
    _stream_oai_sse,
    _sync_oai_response,
    _tool_calls_from_content,
    _translate_oai_messages,
    _translate_tool_choice,
    _translate_tools,
)
from kernel.clock import WallTime
from kernel.identity import ModelName, ProviderName, RequestId, RouteKey, TenantId
from kernel.types import (
    BetaPosterior,
    Capability,
    CircuitState,
    CircuitStatus,
    Content,
    CostModel,
    Message,
    NormalizedChunk,
    NormalizedResponse,
    Route,
    RouteSnapshot,
    RouteState,
    TextPart,
    ToolChoiceAuto,
    ToolChoiceNamed,
    ToolChoiceNone,
    ToolChoiceRequired,
    ToolResultPart,
    ToolUsePart,
    WorkloadClass,
)
from ops.settings import AdminSettings, HttpSettings, Settings, StorageSettings
from orchestration.results import Result, StreamingResult
from state.tenants import InMemoryTenantRegistry


class _FakeState:
    def __init__(self) -> None:
        route = Route(
            key=RouteKey("fake/model"),
            provider=ProviderName("fake"),
            model=ModelName("model"),
            capabilities=Capability.CHAT | Capability.STREAMING | Capability.TOOLS,
            advertised_context=32_000,
            honest_context=16_000,
            adapter_name="fake",
            iq_curated=50,
            cost=CostModel.free(),
        )
        state = RouteState(
            circuit=CircuitStatus(
                state=CircuitState.CLOSED,
                open_until=None,
                reason=None,
                consecutive_opens=0,
                last_close_attempt=None,
            ),
            success_posterior=BetaPosterior.prior(),
            latency_ewma_s=0.0,
            latency_p95_s=0.0,
            last_event_at=None,
            iq_observed=None,
            iq_variance=None,
            workload_iq={},
            consecutive_failures=0,
        )
        snap = SimpleNamespace(routes=(RouteSnapshot(route, state),))
        self.bus = SimpleNamespace(snapshot=lambda: snap)
        self.budgets = SimpleNamespace(has_capacity=lambda provider: True)
        self.tenants = InMemoryTenantRegistry({})


# ---------------------------------------------------------------------------
# Pure unit: encode / decode
# ---------------------------------------------------------------------------


def test_parse_assistant_tool_calls_string_and_object_args() -> None:
    parts = _parse_assistant_tool_calls(
        [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "search_mental_models",
                    "arguments": '{"query":"x","max_results":5}',
                },
            },
            {
                "function": {
                    "name": "done",
                    "arguments": {"answer": "hi"},
                },
            },
        ]
    )
    assert len(parts) == 2
    assert parts[0] == ToolUsePart(
        id="call_1",
        name="search_mental_models",
        arguments='{"query":"x","max_results":5}',
    )
    # second item had no id → synthetic call_{i} with i=1
    assert parts[1].id == "call_1"
    assert parts[1].name == "done"
    assert json.loads(parts[1].arguments) == {"answer": "hi"}


def test_parse_assistant_tool_calls_missing_name_raises() -> None:
    with pytest.raises(OpenAIWireError):
        _parse_assistant_tool_calls([{"function": {"arguments": "{}"}}])


def test_translate_oai_messages_assistant_tool_calls_and_tool_result() -> None:
    system, messages = _translate_oai_messages(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "find me"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "type": "function",
                        "function": {
                            "name": "search_mental_models",
                            "arguments": '{"query":"viewer","max_results":3}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_abc",
                "content": '[{"id":"mm-1"}]',
            },
        ]
    )
    assert system == Content.text("sys")
    assert len(messages) == 3
    assert messages[0] == Message(role="user", content=Content.text("find me"))
    asst = messages[1]
    assert asst.role == "assistant"
    assert asst.content.has_tool_uses()
    assert not asst.content.text_only()
    tool_part = next(p for p in asst.content.parts if isinstance(p, ToolUsePart))
    assert tool_part.id == "call_abc"
    assert tool_part.name == "search_mental_models"
    tr = messages[2]
    assert tr.role == "tool"
    assert isinstance(tr.content.parts[0], ToolResultPart)
    assert tr.content.parts[0].tool_use_id == "call_abc"


def test_tool_message_requires_tool_call_id() -> None:
    with pytest.raises(OpenAIWireError, match="tool_call_id"):
        _translate_oai_messages([{"role": "tool", "content": "x"}])


def test_tool_calls_from_content_round_trip() -> None:
    content = Content(
        parts=(
            ToolUsePart(
                id="call_x",
                name="search_observations",
                arguments='{"query":"z","max_tokens":100}',
            ),
        )
    )
    encoded = _tool_calls_from_content(content)
    assert encoded == [
        {
            "id": "call_x",
            "type": "function",
            "function": {
                "name": "search_observations",
                "arguments": '{"query":"z","max_tokens":100}',
            },
        }
    ]
    decoded = _parse_assistant_tool_calls(encoded)
    assert decoded == content.parts


def test_assistant_oai_message_tool_only_uses_null_content() -> None:
    content = Content(parts=(ToolUsePart(id="c1", name="done", arguments='{"answer":"ok"}'),))
    msg = _assistant_oai_message(content)
    assert msg["role"] == "assistant"
    assert msg["content"] is None
    assert msg["tool_calls"][0]["id"] == "c1"


def test_assistant_oai_message_text_only_omits_tool_calls() -> None:
    msg = _assistant_oai_message(Content.text("hello"))
    assert msg == {"role": "assistant", "content": "hello"}
    assert "tool_calls" not in msg


def test_assistant_oai_message_text_and_tools() -> None:
    content = Content(
        parts=(
            TextPart(text="thinking"),
            ToolUsePart(id="c1", name="recall", arguments="{}"),
        )
    )
    msg = _assistant_oai_message(content)
    assert msg["content"] == "thinking"
    assert len(msg["tool_calls"]) == 1


def test_translate_tool_choice_matrix() -> None:
    assert isinstance(_translate_tool_choice(None), ToolChoiceAuto)
    assert isinstance(_translate_tool_choice("auto"), ToolChoiceAuto)
    assert isinstance(_translate_tool_choice("none"), ToolChoiceNone)
    assert isinstance(_translate_tool_choice("required"), ToolChoiceRequired)
    named = _translate_tool_choice(
        {"type": "function", "function": {"name": "search_mental_models"}}
    )
    assert isinstance(named, ToolChoiceNamed)
    assert named.name == "search_mental_models"
    with pytest.raises(OpenAIWireError):
        _translate_tool_choice("bogus")


def test_translate_tools_preserves_schema() -> None:
    tools = _translate_tools(
        [
            {
                "type": "function",
                "function": {
                    "name": "search_mental_models",
                    "description": "search",
                    "parameters": {
                        "type": "object",
                        "properties": {"max_results": {"type": "integer"}},
                    },
                },
            }
        ]
    )
    assert len(tools) == 1
    assert tools[0].name == "search_mental_models"
    schema = json.loads(tools[0].parameters_json)
    assert schema["properties"]["max_results"]["type"] == "integer"


def _fake_result(content: Content, finish: str = "stop") -> Result:
    return Result(
        request_id=RequestId("req1"),
        tenant=TenantId("default"),
        workload=WorkloadClass.AGENT,
        response=NormalizedResponse(
            content=content,
            finish_reason=finish,  # type: ignore[arg-type]
            prompt_tokens=10,
            completion_tokens=5,
            served_route=RouteKey("Groq/meta-llama/llama-4-scout-17b-16e-instruct"),
            served_at=WallTime(0.0),
            latency_s=0.1,
            cost_usd=0.0,
        ),
        attempts=(),
        cache_hit=False,
        served_at=WallTime(0.0),
        total_latency_s=0.1,
    )


def test_sync_oai_response_tool_only() -> None:
    content = Content(
        parts=(
            ToolUsePart(
                id="call_abc",
                name="search_mental_models",
                arguments='{"query":"x","max_results":5}',
            ),
        )
    )
    body = _sync_oai_response(_fake_result(content, "tool_calls"), "llama-4-scout")
    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    msg = choice["message"]
    assert msg["content"] is None
    assert msg["tool_calls"][0]["function"]["name"] == "search_mental_models"
    assert msg["tool_calls"][0]["id"] == "call_abc"


def test_sync_oai_response_coerces_string_max_results_for_any_tool_choice() -> None:
    """auto path: model emits string ints; client schema wants integer."""
    from kernel.types import Tool

    tools = (
        Tool(
            name="search_mental_models",
            description="",
            parameters_json=json.dumps(
                {
                    "type": "object",
                    "properties": {
                        "max_results": {"type": "integer"},
                        "query": {"type": "string"},
                    },
                }
            ),
        ),
    )
    content = Content(
        parts=(
            ToolUsePart(
                id="call_auto",
                name="search_mental_models",
                arguments='{"max_results":"5","query":"test_viewer"}',
            ),
        )
    )
    body = _sync_oai_response(
        _fake_result(content, "tool_calls"),
        "llama-4-scout",
        tools=tools,
    )
    args = json.loads(body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
    assert args["max_results"] == 5
    assert type(args["max_results"]) is int
    assert args["query"] == "test_viewer"


def test_sync_oai_response_text_only() -> None:
    body = _sync_oai_response(_fake_result(Content.text("hi")), "m")
    msg = body["choices"][0]["message"]
    assert msg["content"] == "hi"
    assert "tool_calls" not in msg


@pytest.mark.asyncio
async def test_stream_oai_sse_emits_tool_call_deltas() -> None:
    async def chunks():
        yield NormalizedChunk(
            tool_use_deltas=(ToolUsePart(id="call_1", name="recall", arguments='{"q":'),),
        )
        yield NormalizedChunk(
            tool_use_deltas=(ToolUsePart(id="call_1", name="", arguments='"x"}'),),
        )
        yield NormalizedChunk(finish_reason="tool_calls")

    class _Fin:
        async def get(self):
            return None

    stream = StreamingResult(
        request_id=RequestId("req_stream"),
        tenant=TenantId("default"),
        workload=WorkloadClass.AGENT,
        chunks=chunks(),
        finalize=_Fin(),  # type: ignore[arg-type]
    )
    events: list[dict] = []
    async for line in _stream_oai_sse(stream, "model"):
        if line.startswith("data: ") and line.strip() != "data: [DONE]":
            events.append(json.loads(line[6:]))

    assert any("tool_calls" in (e["choices"][0]["delta"] or {}) for e in events)
    first_tc = None
    for e in events:
        tcs = e["choices"][0]["delta"].get("tool_calls")
        if tcs:
            first_tc = tcs[0]
            break
    assert first_tc is not None
    assert first_tc["index"] == 0
    assert first_tc["id"] == "call_1"
    # stable index across fragments
    indices = []
    for e in events:
        for tc in e["choices"][0]["delta"].get("tool_calls") or []:
            indices.append(tc["index"])
    assert indices and all(i == 0 for i in indices)
    assert events[-1]["choices"][0]["finish_reason"] == "tool_calls" or any(
        e["choices"][0].get("finish_reason") == "tool_calls" for e in events
    )


# ---------------------------------------------------------------------------
# App-level: fake lifecycle
# ---------------------------------------------------------------------------


def _settings(tmp_path):
    config_dir = tmp_path / "config"
    data_dir = tmp_path / "data"
    config_dir.mkdir()
    data_dir.mkdir()
    (config_dir / "providers.yaml").write_text(
        "providers: {}\nkeyed_models: {}\n", encoding="utf-8"
    )
    (config_dir / "capabilities.yaml").write_text(
        "defaults:\n"
        "  capabilities: [CHAT, STREAMING, TOOLS]\n"
        "  advertised_context: 32000\n"
        "  honest_context: 16000\n"
        "  adapter: fake\n"
        "  iq: 50\n"
        "  input_per_1m_usd: 0\n"
        "  output_per_1m_usd: 0\n"
        "rules: []\n",
        encoding="utf-8",
    )
    return Settings(
        http=HttpSettings(max_body_bytes=1_000_000, request_timeout_s=5.0),
        storage=StorageSettings(data_dir=data_dir, config_dir=config_dir),
        admin=AdminSettings(token=""),
    )


class _CaptureLifecycle:
    def __init__(self, result: Result | None = None) -> None:
        self.last_request = None
        self._result = result

    async def serve(self, request):
        self.last_request = request
        if self._result is None:
            raise AssertionError("no result configured")
        return self._result

    async def serve_stream(self, request):
        self.last_request = request
        raise AssertionError("stream not used in this test")


def test_http_returns_tool_calls_in_response(tmp_path) -> None:
    content = Content(
        parts=(
            ToolUsePart(
                id="call_http",
                name="search_mental_models",
                arguments='{"query":"viewer","max_results":2}',
            ),
        )
    )
    result = _fake_result(content, "tool_calls")
    life = _CaptureLifecycle(result)
    app = create_app(_settings(tmp_path))
    with TestClient(app) as client:
        client.app.state.state_layer = _FakeState()
        client.app.state.lifecycle = life
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "llama-4-scout-17b-16e-instruct",
                "messages": [{"role": "user", "content": "reflect"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "search_mental_models",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "query": {"type": "string"},
                                    "max_results": {"type": "integer"},
                                },
                            },
                        },
                    }
                ],
                "tool_choice": "required",
            },
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    msg = data["choices"][0]["message"]
    assert data["choices"][0]["finish_reason"] == "tool_calls"
    assert msg["content"] is None
    assert msg["tool_calls"][0]["id"] == "call_http"
    assert msg["tool_calls"][0]["function"]["name"] == "search_mental_models"
    # ingress tool_choice + tools reached lifecycle
    assert life.last_request is not None
    assert isinstance(life.last_request.tool_choice, ToolChoiceRequired)
    assert len(life.last_request.tools) == 1


def test_http_ingress_multiturn_tools(tmp_path) -> None:
    life = _CaptureLifecycle(_fake_result(Content.text("done"), "stop"))
    app = create_app(_settings(tmp_path))
    with TestClient(app) as client:
        client.app.state.state_layer = _FakeState()
        client.app.state.lifecycle = life
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "llama-4-scout-17b-16e-instruct",
                "messages": [
                    {"role": "user", "content": "what do you know?"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_prev",
                                "type": "function",
                                "function": {
                                    "name": "search_mental_models",
                                    "arguments": '{"query":"q","max_results":1}',
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_prev",
                        "content": "[]",
                    },
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "search_mental_models",
                            "parameters": {"type": "object"},
                        },
                    }
                ],
            },
        )
    assert resp.status_code == 200, resp.text
    req = life.last_request
    assert req is not None
    assert len(req.messages) == 3
    assert req.messages[1].content.has_tool_uses()
    assert req.messages[2].content.has_tool_results()
    assert req.messages[2].content.parts[0].tool_use_id == "call_prev"
