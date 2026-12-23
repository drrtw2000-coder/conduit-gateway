from __future__ import annotations

import json
from pathlib import Path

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
)

_FIXTURE = Path(__file__).parent / "fixtures" / "workload_corpus.jsonl"


def _response_format(name: str):
    if name == "json_object":
        return ResponseFormatJsonObject()
    if name == "json_schema":
        return ResponseFormatJsonSchema(name="fixture", schema_json="{}", strict=False)
    return ResponseFormatText()


def _request(row: dict) -> CanonicalRequest:
    tools = (
        (Tool(name="fixture_tool", description="", parameters_json="{}"),) if row["tools"] else ()
    )
    return CanonicalRequest(
        id=new_request_id(),
        tenant=DEFAULT_TENANT,
        session=new_session_id(),
        received_at=now_mono(),
        deadline=deadline_in(duration(30.0)),
        system=Content.empty(),
        messages=(Message(role="user", content=Content.text(row["text"])),),
        tools=tools,
        tool_choice=ToolChoiceAuto(),
        response_format=_response_format(row["response_format"]),
        sampling=SamplingParams(max_tokens=int(row["max_tokens"])),
        stream=False,
        requested_model=None,
        requested_provider=None,
    )


def test_workload_classification_corpus_accuracy():
    rows = [json.loads(line) for line in _FIXTURE.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 200

    classifier = WorkloadClassifier()
    correct = 0
    for row in rows:
        got = classifier.classify(_request(row)).value
        if got == row["expected"]:
            correct += 1

    assert correct / len(rows) >= 0.95
