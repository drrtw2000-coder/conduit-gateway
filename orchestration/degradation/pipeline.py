"""
Degradation strategies.

Given a request and a route's capabilities, choose how to transform
the request before sending and how to repair the response after. The
strategies form a small, closed set:

- NativeStrategy: no transformation. Used when the route supports
  everything requested natively.
- PromptedJsonStrategy: rewrite system prompt to coerce JSON output;
  parse JSON from text post-hoc; validate against schema if provided.
- PromptedToolStrategy: rewrite system prompt with a tool-call schema
  embedded; parse tool calls from text post-hoc.

Each candidate gets its own DegradationPlan. The executor uses plan.kind
to decide whether candidates are homogeneous (hedge) or heterogeneous
(cascade).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, replace
from typing import Final, Literal

from brain.selector import Selection
from kernel.errors import ClassifiedError, ErrorClass
from kernel.identity import RouteKey
from kernel.schema import matches_schema
from kernel.types import (
    CanonicalRequest,
    Capability,
    Content,
    NormalizedResponse,
    ResponseFormatJsonObject,
    ResponseFormatJsonSchema,
    ResponseFormatText,
    TextPart,
    Tool,
    ToolChoiceAuto,
    ToolChoiceRequired,
    ToolUsePart,
)

__all__ = ["DegradationPipeline", "DegradationPlan", "PlanKind"]


log = logging.getLogger(__name__)


PlanKind = Literal["none", "prompted_json", "prompted_tool", "prompted_both"]


_JSON_NUDGE: Final[str] = (
    "You MUST respond with a single valid JSON object and absolutely no other text. "
    "Do not wrap in markdown. Do not include preamble or explanation. "
    "The entire response must be parseable by JSON.parse()."
)


_TOOL_NUDGE_TEMPLATE: Final[str] = (
    "You have access to these tools. To call a tool, respond with a single JSON object "
    'of the form: {{"tool_calls": [{{"name": "<tool>", "arguments": {{...}}}}]}}. '
    "Do not wrap in markdown. If no tool is needed, respond with plain text.\n\n"
    "Available tools:\n{tools_block}"
)


_FENCE_RE: Final[re.Pattern[str]] = re.compile(
    r"```(?:json)?\s*\n?(.*?)\n?\s*```",
    re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True, slots=True)
class DegradationPlan:
    kind: PlanKind

    def pre_request(self, request: CanonicalRequest) -> CanonicalRequest:
        if self.kind == "none":
            return request
        if self.kind == "prompted_json":
            return _add_to_system(_strip_json_format(request), _JSON_NUDGE)
        if self.kind == "prompted_tool":
            return _add_to_system(_strip_tools(request), _format_tool_nudge(request.tools))
        if self.kind == "prompted_both":
            r = _strip_json_format(_strip_tools(request))
            r = _add_to_system(r, _format_tool_nudge(request.tools))
            r = _add_to_system(r, _JSON_NUDGE)
            return r
        return request

    def post_response(
        self,
        response: NormalizedResponse,
        original_request: CanonicalRequest,
    ) -> NormalizedResponse:
        if self.kind == "none":
            return response

        text = response.content.text_only()
        repaired = response

        if "json" in self.kind:
            json_obj = _extract_json(text)
            if json_obj is None:
                raise ClassifiedError(
                    ErrorClass.JSON_VIOLATED,
                    f"degraded JSON unparseable: {text[:200]}",
                )
            # If schema present, validate
            rf = original_request.response_format
            if isinstance(rf, ResponseFormatJsonSchema):
                if not matches_schema(json_obj, rf.schema_json):
                    raise ClassifiedError(
                        ErrorClass.SCHEMA_INVALID,
                        f"degraded JSON doesn't match schema: {text[:200]}",
                    )
            text = json.dumps(json_obj, ensure_ascii=False)
            repaired = replace(
                repaired,
                content=Content(parts=(TextPart(text=text),)),
            )

        if "tool" in self.kind:
            tool_calls = _extract_tool_calls(text)
            if tool_calls:
                parts = tuple(
                    ToolUsePart(
                        id=f"call_{i}",
                        name=tc["name"],
                        arguments=json.dumps(tc.get("arguments", {}), ensure_ascii=False),
                    )
                    for i, tc in enumerate(tool_calls)
                )
                repaired = replace(
                    repaired,
                    content=Content(parts=parts),
                    finish_reason="tool_calls",
                )
            elif isinstance(original_request.tool_choice, ToolChoiceRequired):
                raise ClassifiedError(
                    ErrorClass.TOOL_UNSUPPORTED,
                    f"tool_choice=required but no parsable tool_calls in: {text[:200]}",
                )

        return repaired


class DegradationPipeline:
    """Compute a plan per candidate."""

    def plans_for(
        self,
        request: CanonicalRequest,
        selection: Selection,
    ) -> dict[RouteKey, DegradationPlan]:
        out: dict[RouteKey, DegradationPlan] = {}
        for c in selection.candidates:
            out[c.snapshot.route.key] = self._plan_for_route(request, c.snapshot.route)
        return out

    def _plan_for_route(self, request: CanonicalRequest, route) -> DegradationPlan:
        needs_json = False
        needs_tool = False

        if isinstance(
            request.response_format, (ResponseFormatJsonObject, ResponseFormatJsonSchema)
        ):
            if (route.capabilities & Capability.JSON_MODE) == Capability(0):
                needs_json = True

        if request.tools:
            if (route.capabilities & Capability.TOOLS) == Capability(0):
                needs_tool = True

        if needs_json and needs_tool:
            return DegradationPlan(kind="prompted_both")
        if needs_json:
            return DegradationPlan(kind="prompted_json")
        if needs_tool:
            return DegradationPlan(kind="prompted_tool")
        return DegradationPlan(kind="none")


# ----------------------------------------------------------------------
# Request manipulation helpers
# ----------------------------------------------------------------------


def _add_to_system(request: CanonicalRequest, addendum: str) -> CanonicalRequest:
    existing = request.system.text_only()
    new_text = (existing + "\n\n" + addendum) if existing else addendum
    return replace(request, system=Content(parts=(TextPart(text=new_text),)))


def _strip_json_format(request: CanonicalRequest) -> CanonicalRequest:
    return replace(request, response_format=ResponseFormatText())


def _strip_tools(request: CanonicalRequest) -> CanonicalRequest:
    return replace(request, tools=(), tool_choice=ToolChoiceAuto())


def _format_tool_nudge(tools: tuple[Tool, ...]) -> str:
    lines: list[str] = []
    for t in tools:
        lines.append(f"- {t.name}: {t.description}")
        lines.append(f"  Parameters schema:\n{t.parameters_json}")
    block = "\n".join(lines) if lines else "(none)"
    return _TOOL_NUDGE_TEMPLATE.format(tools_block=block)


# ----------------------------------------------------------------------
# Response parsing helpers
# ----------------------------------------------------------------------


def _extract_json(text: str) -> object | None:
    if not text:
        return None
    stripped = text.strip()
    # Direct parse
    obj = _try_parse(stripped)
    if obj is not None:
        return obj
    # Fenced block
    m = _FENCE_RE.search(stripped)
    if m:
        obj = _try_parse(m.group(1).strip())
        if obj is not None:
            return obj
    # Brace/bracket bounds
    for open_ch, close_ch in [("{", "}"), ("[", "]")]:
        bounds = _find_bounds(stripped, open_ch, close_ch)
        if bounds:
            obj = _try_parse(stripped[bounds[0] : bounds[1] + 1])
            if obj is not None:
                return obj
    return None


def _try_parse(s: str) -> object | None:
    try:
        return json.loads(s)
    except (json.JSONDecodeError, ValueError):
        return None


def _find_bounds(text: str, open_ch: str, close_ch: str) -> tuple[int, int] | None:
    depth = 0
    start = -1
    in_str = False
    escape = False
    for i, ch in enumerate(text):
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == open_ch:
            if depth == 0:
                start = i
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0 and start != -1:
                return start, i
    return None


def _extract_tool_calls(text: str) -> list[dict]:
    obj = _extract_json(text)
    if obj is None:
        return []
    candidates: list = []
    if isinstance(obj, list):
        candidates = obj
    elif isinstance(obj, dict):
        if "tool_calls" in obj and isinstance(obj["tool_calls"], list):
            candidates = obj["tool_calls"]
        elif "function_call" in obj and isinstance(obj["function_call"], dict):
            fc = obj["function_call"]
            return [{"name": fc.get("name", ""), "arguments": fc.get("arguments", {})}]
        else:
            return []
    out: list[dict] = []
    for c in candidates:
        if not isinstance(c, dict):
            continue
        name = c.get("name") or (c.get("function") or {}).get("name")
        if not name:
            continue
        args = c.get("arguments") or (c.get("function") or {}).get("arguments") or {}
        if isinstance(args, str):
            args = _try_parse(args) or {"_raw": args}
        out.append({"name": name, "arguments": args})
    return out
