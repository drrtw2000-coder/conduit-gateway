from __future__ import annotations

import json
import logging
import time
from json import JSONDecodeError
from typing import AsyncIterator, cast

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from edge.frontends import _sse as _ssep
from edge.middleware.admission import admit_request
from kernel.clock import now_mono
from kernel.errors import GatewayError
from kernel.identity import ModelName, ProviderName, SessionId, TenantId
from kernel.types import (
    CanonicalRequest,
    Content,
    ContentPart,
    Message,
    ResponseFormatJsonObject,
    ResponseFormatJsonSchema,
    ResponseFormatText,
    Role,
    SamplingParams,
    TextPart,
    Tool,
    ToolChoice,
    ToolChoiceAuto,
    ToolChoiceNamed,
    ToolChoiceNone,
    ToolChoiceRequired,
    ToolResultPart,
    ToolUsePart,
)
from orchestration.lifecycle import Lifecycle
from orchestration.results import Result, StreamingResult

router = APIRouter()

log = logging.getLogger(__name__)


class OpenAIWireError(Exception):
    def __init__(
        self,
        status: int,
        message: str,
        type: str = "invalid_request_error",
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.type = type


_ALLOWED_ROLES = {"system", "user", "assistant", "tool"}


@router.post("/v1/chat/completions", response_model=None)
async def chat_completions(
    request: Request,
    _admit: object = Depends(admit_request),
) -> StreamingResponse | dict[str, object]:
    lifecycle: Lifecycle = request.app.state.lifecycle
    tenant: TenantId = request.state.tenant
    deadline = request.state.deadline
    req_id = request.state.request_id
    body = await _read_json_body(request)

    model = _required_str(body, "model")
    provider_header = request.headers.get("X-Conduit-Provider")
    system, messages = _translate_oai_messages(body.get("messages", []))
    tools = _translate_tools(body.get("tools", []))
    tool_choice = _translate_tool_choice(body.get("tool_choice"))
    response_format = _translate_response_format(body.get("response_format", {}))
    sampling = _translate_sampling(body)
    stream = _as_bool(body.get("stream", False))

    log.info(
        "[%s] >>> INCOMING  model=%r  provider=%r  stream=%s  msgs=%d  tools=%d  "
        "tool_choice=%s  reasoning_effort=%r  reasoning_format=%r",
        req_id,
        model,
        provider_header,
        stream,
        len(messages),
        len(tools),
        _tool_choice_label(tool_choice),
        sampling.reasoning_effort,
        sampling.reasoning_format,
    )

    canonical = CanonicalRequest(
        id=req_id,
        tenant=tenant,
        session=SessionId(request.headers.get("X-Session-Id", "")),
        received_at=now_mono(),
        deadline=deadline,
        system=system,
        messages=messages,
        tools=tools,
        tool_choice=tool_choice,
        response_format=response_format,
        sampling=sampling,
        stream=stream,
        requested_model=ModelName(model),
        requested_provider=_optional_provider(provider_header),
    )

    wants_reasoning = _wants_reasoning(sampling)

    if canonical.stream:
        stream_result: StreamingResult = await lifecycle.serve_stream(canonical)
        log.info("[%s] <<< STREAM started", req_id)
        return StreamingResponse(
            _stream_oai_sse(stream_result, model, wants_reasoning=wants_reasoning),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    sync_result: Result = await lifecycle.serve(canonical)
    resp = sync_result.response
    n_tools = sum(1 for p in resp.content.parts if isinstance(p, ToolUsePart))
    log.info(
        "[%s] <<< RESPONSE  route=%s  latency=%.2fs  prompt_t=%d  comp_t=%d  "
        "cost=$%.6f  finish=%s  tool_calls=%d",
        req_id,
        resp.served_route,
        resp.latency_s,
        resp.prompt_tokens,
        resp.completion_tokens,
        resp.cost_usd,
        resp.finish_reason,
        n_tools,
    )
    return _sync_oai_response(sync_result, model, tools=tools, wants_reasoning=wants_reasoning)


# ---------------------------------------------------------------------------
# Ingress: messages / tools / tool_choice
# ---------------------------------------------------------------------------


def _translate_oai_messages(raw_messages: object) -> tuple[Content, tuple[Message, ...]]:
    system = Content.empty()
    out: list[Message] = []
    for item in _dict_list(raw_messages):
        role = _required_str(item, "role")
        if role not in _ALLOWED_ROLES:
            raise OpenAIWireError(400, f"Unsupported role: {role}")

        if role == "tool":
            tool_call_id = _as_str(item.get("tool_call_id", ""))
            if not tool_call_id:
                raise OpenAIWireError(400, "tool messages require tool_call_id")
            content = item.get("content", "")
            text = content if isinstance(content, str) else _content_text(content)
            out.append(
                Message(
                    role=cast(Role, role),
                    content=Content(parts=(ToolResultPart(tool_use_id=tool_call_id, text=text),)),
                )
            )
            continue

        content = item.get("content", "")
        text = content if isinstance(content, str) else _content_text(content)
        if role == "system":
            system = Content.text(text)
            continue

        if role == "assistant":
            parts: list[ContentPart] = []
            if text:
                parts.append(TextPart(text=text))
            parts.extend(_parse_assistant_tool_calls(item.get("tool_calls")))
            if not parts:
                parts.append(TextPart(text=""))
            out.append(Message(role=cast(Role, role), content=Content(parts=tuple(parts))))
            continue

        # user
        out.append(Message(role=cast(Role, role), content=Content.text(text)))
    return system, tuple(out)


def _parse_assistant_tool_calls(raw: object) -> tuple[ToolUsePart, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise OpenAIWireError(400, "tool_calls must be an array")
    out: list[ToolUsePart] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise OpenAIWireError(400, f"tool_calls[{i}] must be an object")
        fn = item.get("function")
        if not isinstance(fn, dict):
            raise OpenAIWireError(400, f"tool_calls[{i}].function is required")
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            raise OpenAIWireError(400, f"tool_calls[{i}].function.name is required")
        call_id = item.get("id")
        if not isinstance(call_id, str) or not call_id:
            call_id = f"call_{i}"
        args = fn.get("arguments", "")
        if args is None:
            args_str = ""
        elif isinstance(args, str):
            args_str = args
        elif isinstance(args, (dict, list)):
            args_str = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
        else:
            raise OpenAIWireError(
                400,
                f"tool_calls[{i}].function.arguments must be a string or object",
            )
        out.append(ToolUsePart(id=call_id, name=name, arguments=args_str))
    return tuple(out)


def _translate_tools(raw_tools: object) -> tuple[Tool, ...]:
    tools: list[Tool] = []
    for item in _dict_list(raw_tools):
        function = item.get("function")
        if not isinstance(function, dict):
            continue
        name = _required_str(function, "name")
        try:
            parameters_json = json.dumps(function.get("parameters", {}), separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise OpenAIWireError(400, "Tool parameters must be JSON serializable") from exc
        tools.append(
            Tool(
                name=name,
                description=_as_str(function.get("description", "")),
                parameters_json=parameters_json,
            )
        )
    return tuple(tools)


def _translate_tool_choice(raw: object) -> ToolChoice:
    if raw is None:
        return ToolChoiceAuto()
    if isinstance(raw, str):
        key = raw.lower()
        if key == "auto":
            return ToolChoiceAuto()
        if key == "none":
            return ToolChoiceNone()
        if key == "required":
            return ToolChoiceRequired()
        raise OpenAIWireError(400, f"Unsupported tool_choice: {raw!r}")
    if isinstance(raw, dict):
        raw_type = raw.get("type")
        if raw_type == "function":
            fn = raw.get("function")
            if not isinstance(fn, dict):
                raise OpenAIWireError(400, "tool_choice.function must be an object")
            name = fn.get("name")
            if not isinstance(name, str) or not name:
                raise OpenAIWireError(400, "tool_choice.function.name is required")
            return ToolChoiceNamed(name=name)
        if raw_type == "auto":
            return ToolChoiceAuto()
        if raw_type == "none":
            return ToolChoiceNone()
        if raw_type == "required":
            return ToolChoiceRequired()
        raise OpenAIWireError(400, f"Unsupported tool_choice.type: {raw_type!r}")
    raise OpenAIWireError(400, "tool_choice must be a string or object")


def _tool_choice_label(choice: ToolChoice) -> str:
    if isinstance(choice, ToolChoiceAuto):
        return "auto"
    if isinstance(choice, ToolChoiceNone):
        return "none"
    if isinstance(choice, ToolChoiceRequired):
        return "required"
    if isinstance(choice, ToolChoiceNamed):
        return f"named:{choice.name}"
    return "auto"


def _translate_response_format(
    raw: object,
) -> ResponseFormatJsonObject | ResponseFormatJsonSchema | ResponseFormatText:
    if not isinstance(raw, dict):
        return ResponseFormatText()
    raw_type = raw.get("type")
    if raw_type == "json_object":
        return ResponseFormatJsonObject()
    if raw_type == "json_schema":
        schema = raw.get("json_schema")
        if not isinstance(schema, dict):
            raise OpenAIWireError(400, "response_format.json_schema must be an object")
        return ResponseFormatJsonSchema(
            name=_as_str(schema.get("name", "schema")),
            schema_json=json.dumps(schema.get("schema", {}), separators=(",", ":")),
            strict=_as_bool(schema.get("strict", False)),
        )
    return ResponseFormatText()


def _translate_sampling(body: dict[str, object]) -> SamplingParams:
    stop = body.get("stop", ())
    stop_values: tuple[str, ...]
    if isinstance(stop, str):
        stop_values = (stop,)
    elif isinstance(stop, list):
        stop_values = tuple(_as_str(v) for v in stop)
    else:
        stop_values = ()

    reasoning_effort = body.get("reasoning_effort")
    if reasoning_effort is not None and not isinstance(reasoning_effort, str):
        raise OpenAIWireError(400, "reasoning_effort must be a string")
    if isinstance(reasoning_effort, str):
        reasoning_effort = reasoning_effort.strip().lower() or None
        allowed_effort = {"none", "default", "low", "medium", "high"}
        if reasoning_effort is not None and reasoning_effort not in allowed_effort:
            raise OpenAIWireError(
                400,
                f"reasoning_effort must be one of {sorted(allowed_effort)}",
            )

    reasoning_format = body.get("reasoning_format")
    if reasoning_format is not None and not isinstance(reasoning_format, str):
        raise OpenAIWireError(400, "reasoning_format must be a string")
    if isinstance(reasoning_format, str):
        reasoning_format = reasoning_format.strip().lower() or None
        allowed_fmt = {"parsed", "raw", "hidden"}
        if reasoning_format is not None and reasoning_format not in allowed_fmt:
            raise OpenAIWireError(
                400,
                f"reasoning_format must be one of {sorted(allowed_fmt)}",
            )

    include_reasoning: bool | None
    if "include_reasoning" not in body:
        include_reasoning = None
    else:
        include_reasoning = _as_bool(body.get("include_reasoning"))

    # Groq: mutually exclusive
    if reasoning_format is not None and include_reasoning is not None:
        raise OpenAIWireError(
            400,
            "reasoning_format and include_reasoning are mutually exclusive",
        )

    return SamplingParams(
        max_tokens=_as_int(body.get("max_completion_tokens", body.get("max_tokens", 4096))),
        temperature=_as_float(body.get("temperature", 1.0)),
        top_p=_optional_float(body.get("top_p")),
        stop=stop_values,
        seed=_optional_int(body.get("seed")),
        reasoning_effort=reasoning_effort,
        reasoning_format=reasoning_format,
        include_reasoning=include_reasoning,
    )


# ---------------------------------------------------------------------------
# Egress: tool_calls encode + sync / stream responses
# ---------------------------------------------------------------------------


def _oai_tool_call_from_part(part: ToolUsePart, *, synthetic_index: int = 0) -> dict[str, object]:
    call_id = part.id if part.id else f"call_{synthetic_index}"
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": part.name, "arguments": part.arguments},
    }


def _tool_calls_from_content(
    content: Content,
    tools: tuple[Tool, ...] = (),
) -> list[dict[str, object]]:
    from effects.adapters._tool_args import coerce_tool_use, tools_by_name

    by_name = tools_by_name(tools) if tools else {}
    out: list[dict[str, object]] = []
    for i, part in enumerate(content.parts):
        if isinstance(part, ToolUsePart):
            if by_name:
                part = coerce_tool_use(part, by_name)
            out.append(_oai_tool_call_from_part(part, synthetic_index=i))
    return out


def _assistant_oai_message(
    content: Content,
    tools: tuple[Tool, ...] = (),
) -> dict[str, object]:
    text = content.text_only()
    tool_calls = _tool_calls_from_content(content, tools=tools)
    msg: dict[str, object] = {"role": "assistant"}
    if tool_calls:
        msg["content"] = text if text else None
        msg["tool_calls"] = tool_calls
    else:
        msg["content"] = text
    return msg


def _stream_oai_sse(
    result: StreamingResult,
    requested_model: str,
    *,
    wants_reasoning: bool = False,
) -> AsyncIterator[str]:
    async def _iter() -> AsyncIterator[str]:
        template_id = f"chatcmpl-{result.request_id}"
        created = int(time.time())
        id_to_index: dict[str, int] = {}
        next_index = 0
        last_active_index: int | None = None

        async for chunk in result.chunks:
            delta: dict[str, object] = {}
            if chunk.content_delta:
                delta["content"] = chunk.content_delta

            if wants_reasoning and chunk.reasoning_delta:
                delta["reasoning_content"] = chunk.reasoning_delta

            if chunk.tool_use_deltas:
                tool_deltas: list[dict[str, object]] = []
                for tc in chunk.tool_use_deltas:
                    if tc.id:
                        if tc.id not in id_to_index:
                            id_to_index[tc.id] = next_index
                            next_index += 1
                        idx = id_to_index[tc.id]
                        last_active_index = idx
                    elif last_active_index is not None:
                        idx = last_active_index
                    else:
                        idx = next_index
                        next_index += 1
                        last_active_index = idx

                    entry: dict[str, object] = {"index": idx}
                    fn: dict[str, object] = {}
                    if tc.id:
                        entry["id"] = tc.id
                        entry["type"] = "function"
                    if tc.name:
                        entry["type"] = "function"
                        if not entry.get("id") and tc.id:
                            entry["id"] = tc.id
                        fn["name"] = tc.name
                    if tc.arguments:
                        fn["arguments"] = tc.arguments
                    if fn:
                        entry["function"] = fn
                    elif tc.id:
                        entry.setdefault("type", "function")
                        entry["function"] = {}
                    tool_deltas.append(entry)
                delta["tool_calls"] = tool_deltas

            if delta or chunk.finish_reason is not None:
                payload: dict[str, object] = {
                    "id": template_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": requested_model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": chunk.finish_reason,
                        }
                    ],
                }
                yield _ssep.sse_data(payload)

        try:
            await result.finalize.get()
        except GatewayError as exc:
            err = {
                "error": {
                    "message": exc.detail,
                    "type": "server_error" if exc.status >= 500 else "invalid_request_error",
                    "code": exc.cause.cls.value if exc.cause else None,
                }
            }
            yield _ssep.sse_data(err)
        except Exception as exc:  # defensive
            yield _ssep.sse_data({"error": {"message": str(exc), "type": "server_error"}})

        yield "data: [DONE]\n\n"

    return _iter()


def _wants_reasoning(sampling: SamplingParams) -> bool:
    if sampling.include_reasoning is True:
        return True
    return sampling.reasoning_format in ("raw", "parsed")


def _sync_oai_response(
    result: Result,
    requested_model: str,
    *,
    tools: tuple[Tool, ...] = (),
    wants_reasoning: bool = False,
) -> dict[str, object]:
    message = _assistant_oai_message(result.response.content, tools=tools)
    if wants_reasoning and result.response.reasoning:
        message["reasoning_content"] = result.response.reasoning
    tool_calls = message.get("tool_calls")
    n_tools = len(tool_calls) if isinstance(tool_calls, list) else 0
    if result.response.finish_reason == "tool_calls" and n_tools == 0:
        log.warning(
            "[%s] finish_reason=tool_calls but message has no tool_calls",
            result.request_id,
        )
    return {
        "id": f"chatcmpl-{result.request_id}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": requested_model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": result.response.finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": result.response.prompt_tokens,
            "completion_tokens": result.response.completion_tokens,
            "total_tokens": result.response.prompt_tokens + result.response.completion_tokens,
        },
    }


# ---------------------------------------------------------------------------
# Wire helpers
# ---------------------------------------------------------------------------


def _dict_list(raw: object) -> list[dict[str, object]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, object]] = []
    for item in raw:
        if isinstance(item, dict):
            out.append({str(k): v for k, v in item.items()})
    return out


async def _read_json_body(request: Request) -> dict[str, object]:
    try:
        body = await request.json()
    except (JSONDecodeError, ValueError) as exc:
        raise OpenAIWireError(400, "Invalid JSON body") from exc
    if not isinstance(body, dict):
        raise OpenAIWireError(400, "Request body must be an object")
    return {str(k): v for k, v in body.items()}


def _content_text(raw: object) -> str:
    if isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            item_type = item.get("type") if isinstance(item, dict) else None
            if isinstance(item, dict) and isinstance(item_type, str) and item_type == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return ""


def _required_str(mapping: dict[str, object], key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value:
        raise OpenAIWireError(400, f"{key} is required")
    return value


def _as_str(value: object) -> str:
    return value if isinstance(value, str) else ""


def _as_int(value: object) -> int:
    if isinstance(value, bool):
        raise OpenAIWireError(400, "Integer value expected")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError as exc:
            raise OpenAIWireError(400, "Integer value expected") from exc
    raise OpenAIWireError(400, "Integer value expected")


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    return _as_int(value)


def _as_float(value: object) -> float:
    if isinstance(value, bool):
        raise OpenAIWireError(400, "Float value expected")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError as exc:
            raise OpenAIWireError(400, "Float value expected") from exc
    raise OpenAIWireError(400, "Float value expected")


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    return _as_float(value)


def _as_bool(value: object) -> bool:
    if isinstance(value, str):
        return value.lower() in ("true", "1", "yes")
    return bool(value)


def _optional_provider(value: object) -> ProviderName | None:
    if isinstance(value, str) and value:
        return ProviderName(value)
    return None
