"""
Tool argument schema helpers.

Providers (e.g. Groq) often reject tool calls when the model emits
stringified numbers (``"max_results": "5"``) against an ``integer`` schema.
We:

1. **Soften** parameter schemas on the wire to the provider so dual
   types are accepted (``integer | string``).
2. **Coerce** completed argument JSON back to the types the client
   declared, so Hindsight always sees real integers/numbers/bools.
"""

from __future__ import annotations

import copy
import json
from typing import Any

from kernel.types import Tool, ToolUsePart

__all__ = [
    "coerce_arguments_json",
    "coerce_tool_use",
    "soften_parameters_schema",
    "tools_by_name",
]


def tools_by_name(tools: tuple[Tool, ...] | list[Tool]) -> dict[str, Tool]:
    return {t.name: t for t in tools}


def soften_parameters_schema(schema: Any) -> Any:
    """Return a deep copy of *schema* where strict scalar types also accept strings.

    ``{"type": "integer"}`` → ``{"type": ["integer", "string"]}``
    Nested ``properties`` / ``items`` / ``anyOf`` are walked.
    """
    if not isinstance(schema, dict):
        return schema
    out = copy.deepcopy(schema)
    _soften_in_place(out)
    return out


def _soften_in_place(node: Any) -> None:
    if isinstance(node, list):
        for item in node:
            _soften_in_place(item)
        return
    if not isinstance(node, dict):
        return

    t = node.get("type")
    if t == "integer":
        node["type"] = ["integer", "string"]
    elif t == "number":
        node["type"] = ["number", "string"]
    elif t == "boolean":
        node["type"] = ["boolean", "string"]
    elif isinstance(t, list):
        # Already a union; ensure string is allowed alongside numeric/bool.
        extras = []
        if "integer" in t or "number" in t or "boolean" in t:
            if "string" not in t:
                extras.append("string")
        if extras:
            node["type"] = list(t) + extras

    for key in ("properties", "patternProperties", "$defs", "definitions"):
        props = node.get(key)
        if isinstance(props, dict):
            for sub in props.values():
                _soften_in_place(sub)

    for key in ("items", "additionalProperties", "not"):
        if key in node and isinstance(node[key], (dict, list)):
            _soften_in_place(node[key])

    for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
        if key in node and isinstance(node[key], list):
            for sub in node[key]:
                _soften_in_place(sub)


def coerce_arguments_json(arguments: str, parameters_schema: dict[str, Any] | None) -> str:
    """Parse *arguments* JSON, coerce scalars to match *parameters_schema*, re-dump.

    On parse failure or non-object root, returns *arguments* unchanged.
    """
    if not arguments or not parameters_schema:
        return arguments
    try:
        data = json.loads(arguments)
    except (json.JSONDecodeError, TypeError):
        return arguments
    if not isinstance(data, dict):
        return arguments
    coerced = _coerce_value(data, parameters_schema)
    if coerced is data:
        return arguments
    return json.dumps(coerced, ensure_ascii=False, separators=(",", ":"))


def coerce_tool_use(part: ToolUsePart, tools: dict[str, Tool]) -> ToolUsePart:
    tool = tools.get(part.name)
    if tool is None or not part.arguments:
        return part
    try:
        schema = json.loads(tool.parameters_json) if tool.parameters_json else None
    except (json.JSONDecodeError, TypeError):
        return part
    if not isinstance(schema, dict):
        return part
    new_args = coerce_arguments_json(part.arguments, schema)
    if new_args == part.arguments:
        return part
    return ToolUsePart(id=part.id, name=part.name, arguments=new_args)


def _schema_types(schema: dict[str, Any]) -> set[str]:
    t = schema.get("type")
    if isinstance(t, str):
        return {t}
    if isinstance(t, list):
        return {x for x in t if isinstance(x, str)}
    return set()


def _coerce_value(value: Any, schema: dict[str, Any] | None) -> Any:
    if schema is None or not isinstance(schema, dict):
        return value

    # anyOf / oneOf: try first matching branch that changes or accepts value
    for key in ("anyOf", "oneOf"):
        alts = schema.get(key)
        if isinstance(alts, list) and alts:
            for alt in alts:
                if isinstance(alt, dict):
                    return _coerce_value(value, alt)
            return value

    types = _schema_types(schema)

    if isinstance(value, dict):
        props = schema.get("properties")
        if not isinstance(props, dict):
            return value
        out: dict[str, Any] = {}
        changed = False
        for k, v in value.items():
            sub = props.get(k) if isinstance(props.get(k), dict) else None
            nv = _coerce_value(v, sub)  # type: ignore[arg-type]
            out[k] = nv
            if nv is not v:
                changed = True
        return out if changed else value

    if isinstance(value, list):
        items_schema = schema.get("items")
        if not isinstance(items_schema, dict):
            return value
        out_list = []
        changed = False
        for item in value:
            ni = _coerce_value(item, items_schema)
            out_list.append(ni)
            if ni is not item:
                changed = True
        return out_list if changed else value

    # Scalars
    if isinstance(value, str):
        if "integer" in types:
            coerced = _as_int(value)
            if coerced is not None:
                return coerced
        if "number" in types:
            coerced_f = _as_float(value)
            if coerced_f is not None:
                # Prefer int when schema allows integer and value is integral
                if "integer" in types and coerced_f == int(coerced_f):
                    return int(coerced_f)
                return coerced_f
        if "boolean" in types:
            low = value.strip().lower()
            if low == "true":
                return True
            if low == "false":
                return False
        return value

    # Float that should be int
    if isinstance(value, float) and "integer" in types and value == int(value):
        return int(value)

    # Bool is subclass of int in Python — leave booleans alone
    if isinstance(value, bool):
        return value

    return value


def _as_int(s: str) -> int | None:
    s = s.strip()
    if not s:
        return None
    try:
        # Reject floats like "5.2" for integer fields
        if any(c in s for c in ".eE"):
            f = float(s)
            if f != int(f):
                return None
            return int(f)
        return int(s)
    except ValueError:
        return None


def _as_float(s: str) -> float | None:
    s = s.strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None
