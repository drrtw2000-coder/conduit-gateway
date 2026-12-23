from dataclasses import replace

from brain.workloads import WorkloadClassifier
from kernel.clock import deadline_in, duration, now_mono
from kernel.identity import DEFAULT_TENANT, new_request_id, new_session_id
from kernel.types import (
    CanonicalRequest,
    Content,
    Message,
    ResponseFormatJsonObject,
    ResponseFormatJsonSchema,
    ResponseFormatText,
    SamplingParams,
    Tool,
    ToolChoiceAuto,
    ToolUsePart,
    WorkloadClass,
)


def make_req(*, text="hello", tools=(), response_format=None, max_tokens=512) -> CanonicalRequest:
    return CanonicalRequest(
        id=new_request_id(),
        tenant=DEFAULT_TENANT,
        session=new_session_id(),
        received_at=now_mono(),
        deadline=deadline_in(duration(30.0)),
        system=Content.empty(),
        messages=(Message(role="user", content=Content.text(text)),),
        tools=tools,
        tool_choice=ToolChoiceAuto(),
        response_format=response_format or ResponseFormatText(),
        sampling=SamplingParams(max_tokens=max_tokens),
        stream=False,
        requested_model=None,
        requested_provider=None,
    )


def test_classify_default_is_chat():
    assert WorkloadClassifier().classify(make_req()) == WorkloadClass.CHAT


def test_classify_tools_is_agent():
    tool = Tool(name="x", description="", parameters_json="{}")
    assert WorkloadClassifier().classify(make_req(tools=(tool,))) == WorkloadClass.AGENT


def test_classify_tool_history_is_agent():
    req = make_req()
    msg = Message(
        role="assistant", content=Content(parts=(ToolUsePart(id="1", name="x", arguments="{}"),))
    )
    req = replace(req, messages=(msg,))
    assert WorkloadClassifier().classify(req) == WorkloadClass.AGENT


def test_classify_json_object_is_extract():
    req = make_req(response_format=ResponseFormatJsonObject())
    assert WorkloadClassifier().classify(req) == WorkloadClass.EXTRACT


def test_classify_json_schema_is_extract():
    req = make_req(
        response_format=ResponseFormatJsonSchema(
            name="x",
            schema_json="{}",
            strict=False,
        )
    )
    assert WorkloadClassifier().classify(req) == WorkloadClass.EXTRACT


def test_classify_code_fences():
    code = "Here is code:\n```python\ndef hello():\n    pass\n```\nAnd more:\n```\nx=1\n```"
    assert WorkloadClassifier().classify(make_req(text=code)) == WorkloadClass.CODE


def test_classify_essay_by_max_tokens():
    assert WorkloadClassifier().classify(make_req(max_tokens=8000)) == WorkloadClass.ESSAY


def test_classify_bulk_dominates():
    code = "```python\ndef x(): pass\n```\n" * 5
    assert (
        WorkloadClassifier().classify(make_req(text=code, max_tokens=64_000)) == WorkloadClass.BULK
    )


def test_agent_dominates_extract():
    tool = Tool(name="x", description="", parameters_json="{}")
    req = make_req(tools=(tool,), response_format=ResponseFormatJsonObject())
    assert WorkloadClassifier().classify(req) == WorkloadClass.AGENT
