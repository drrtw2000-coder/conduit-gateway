"""Schema soften + argument coercion for tool calls."""

from __future__ import annotations

import json

from effects.adapters._tool_args import (
    coerce_arguments_json,
    coerce_tool_use,
    soften_parameters_schema,
    tools_by_name,
)
from kernel.types import Tool, ToolUsePart


def test_soften_integer_accepts_string() -> None:
    schema = {
        "type": "object",
        "properties": {
            "max_results": {"type": "integer"},
            "query": {"type": "string"},
        },
    }
    soft = soften_parameters_schema(schema)
    assert soft["properties"]["max_results"]["type"] == ["integer", "string"]
    assert soft["properties"]["query"]["type"] == "string"
    # original unchanged
    assert schema["properties"]["max_results"]["type"] == "integer"


def test_coerce_max_results_string_to_int() -> None:
    schema = {
        "type": "object",
        "properties": {
            "max_results": {"type": "integer"},
            "query": {"type": "string"},
        },
    }
    raw = '{"max_results":"5","query":"test_viewer"}'
    out = coerce_arguments_json(raw, schema)
    data = json.loads(out)
    assert data["max_results"] == 5
    assert isinstance(data["max_results"], int)
    assert data["query"] == "test_viewer"


def test_coerce_already_int_unchanged_values() -> None:
    schema = {
        "type": "object",
        "properties": {"max_results": {"type": "integer"}},
    }
    raw = '{"max_results":5}'
    out = coerce_arguments_json(raw, schema)
    assert json.loads(out)["max_results"] == 5


def test_coerce_tool_use_via_tool_registry() -> None:
    tool = Tool(
        name="search_mental_models",
        description="",
        parameters_json=json.dumps(
            {
                "type": "object",
                "properties": {
                    "max_results": {"type": "integer"},
                    "max_tokens": {"type": "integer"},
                },
            }
        ),
    )
    part = ToolUsePart(
        id="c1",
        name="search_mental_models",
        arguments='{"max_results":"5","max_tokens":"100"}',
    )
    fixed = coerce_tool_use(part, tools_by_name((tool,)))
    args = json.loads(fixed.arguments)
    assert args == {"max_results": 5, "max_tokens": 100}


def test_coerce_boolean_and_number() -> None:
    schema = {
        "type": "object",
        "properties": {
            "flag": {"type": "boolean"},
            "score": {"type": "number"},
        },
    }
    out = coerce_arguments_json('{"flag":"true","score":"3.5"}', schema)
    data = json.loads(out)
    assert data["flag"] is True
    assert data["score"] == 3.5


def test_coerce_invalid_json_passthrough() -> None:
    schema = {"type": "object", "properties": {"x": {"type": "integer"}}}
    assert coerce_arguments_json("{not json", schema) == "{not json"
