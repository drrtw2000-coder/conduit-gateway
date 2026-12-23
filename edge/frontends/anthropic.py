from __future__ import annotations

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
    Message,
    ResponseFormatText,
    Role,
    SamplingParams,
    ToolChoiceNone,
)
from orchestration.lifecycle import Lifecycle
from orchestration.results import Result, StreamingResult

router = APIRouter()


_ALLOWED_ROLES = {"user", "assistant"}


@router.post("/v1/messages", response_model=None)
async def messages(
    request: Request,
    _admit: object = Depends(admit_request),
) -> StreamingResponse | dict[str, object]:
    lifecycle: Lifecycle = request.app.state.lifecycle
    tenant: TenantId = request.state.tenant
    deadline = request.state.deadline
    req_id = request.state.request_id
    body = await _read_json_body(request)

    model = _required_str(body, "model")
    system = Content.text(_anthropic_text(body.get("system", "")))
    messages = _translate_messages(body.get("messages", []))
    sampling = _translate_sampling(body)
    stream = _as_bool(body.get("stream", False))

    canonical = CanonicalRequest(
        id=req_id,
        tenant=tenant,
        session=SessionId(request.headers.get("X-Session-Id", "")),
        received_at=now_mono(),
        deadline=deadline,
        system=system,
        messages=messages,
        tools=(),
        tool_choice=ToolChoiceNone(),
        response_format=ResponseFormatText(),
        sampling=sampling,
        stream=stream,
        requested_model=ModelName(model),
        requested_provider=_optional_provider(request.headers.get("X-Conduit-Provider")),
    )

    if canonical.stream:
        stream_result: StreamingResult = await lifecycle.serve_stream(canonical)
        return StreamingResponse(
            _stream_anthropic_sse(stream_result, model),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    sync_result: Result = await lifecycle.serve(canonical)
    return _sync_anthropic_response(sync_result, model)


def _translate_messages(raw_messages: object) -> tuple[Message, ...]:
    out: list[Message] = []
    for item in _dict_list(raw_messages):
        role = _required_str(item, "role")
        if role not in _ALLOWED_ROLES:
            raise AnthropicWireError(400, f"Unsupported role: {role}")
        text = _anthropic_text(item.get("content", ""))
        out.append(Message(role=cast(Role, role), content=Content.text(text)))
    return tuple(out)


def _translate_sampling(body: dict[str, object]) -> SamplingParams:
    stop = body.get("stop_sequences", ())
    stop_values: tuple[str, ...]
    if isinstance(stop, str):
        stop_values = (stop,)
    elif isinstance(stop, list):
        stop_values = tuple(_as_str(v) for v in stop)
    else:
        stop_values = ()
    return SamplingParams(
        max_tokens=_as_int(body.get("max_tokens")),
        temperature=_as_float(body.get("temperature", 1.0)),
        top_p=_optional_float(body.get("top_p")),
        stop=stop_values,
    )


def _sse(event: str, payload: dict[str, object]) -> str:
    # P8/P1: orjson hot path (measured 3.28x on the P8 gate benchmark).
    return _ssep.sse_event(event, payload)


def _stream_anthropic_sse(result: StreamingResult, requested_model: str) -> AsyncIterator[str]:
    async def _iter() -> AsyncIterator[str]:
        created = int(time.time())
        yield _sse(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": f"msg_{result.request_id}",
                    "model": requested_model,
                    "created_at": created,
                    "role": "assistant",
                    "content": [],
                    "stop_reason": None,
                },
            },
        )
        # Block framing: Anthropic SDKs require content_block_start/stop
        yield _sse(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        )
        async for chunk in result.chunks:
            if chunk.content_delta:
                yield _sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {
                            "type": "text_delta",
                            "text": chunk.content_delta,
                        },
                    },
                )
        yield _sse("content_block_stop", {"type": "content_block_stop", "index": 0})

        try:
            await result.finalize.get()
        except GatewayError as exc:
            yield _sse(
                "error", {"type": "error", "error": {"type": "api_error", "message": exc.detail}}
            )
            return
        except Exception as exc:
            yield _sse(
                "error", {"type": "error", "error": {"type": "api_error", "message": str(exc)}}
            )
            return

        yield _sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 0},
            },
        )
        yield _sse("message_stop", {"type": "message_stop"})

    return _iter()


def _sync_anthropic_response(result: Result, requested_model: str) -> dict[str, object]:
    stop_reason = "max_tokens" if result.response.finish_reason == "length" else "end_turn"
    return {
        "id": f"msg_{result.request_id}",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": result.response.content.text_only()}],
        "model": requested_model,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": result.response.prompt_tokens,
            "output_tokens": result.response.completion_tokens,
        },
    }


def _anthropic_text(raw: object) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            text = item.get("text")
            if isinstance(text, str):
                parts.append(text)
        return "\n".join(parts)
    return ""


async def _read_json_body(request: Request) -> dict[str, object]:
    try:
        body = await request.json()
    except (JSONDecodeError, ValueError) as exc:
        raise AnthropicWireError(400, "Invalid JSON body") from exc
    if not isinstance(body, dict):
        raise AnthropicWireError(400, "Request body must be an object")
    return {str(k): v for k, v in body.items()}


class AnthropicWireError(Exception):
    def __init__(self, status: int, message: str, type: str = "invalid_request_error") -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.type = type


def _dict_list(raw: object) -> list[dict[str, object]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, object]] = []
    for item in raw:
        if isinstance(item, dict):
            out.append({str(k): v for k, v in item.items()})
    return out


def _required_str(mapping: dict[str, object], key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value:
        raise AnthropicWireError(400, f"{key} is required")
    return value


def _as_str(value: object) -> str:
    return value if isinstance(value, str) else ""


def _as_int(value: object) -> int:
    if isinstance(value, bool):
        raise AnthropicWireError(400, "Integer value expected")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError as exc:
            raise AnthropicWireError(400, "Integer value expected") from exc
    raise AnthropicWireError(400, "Integer value expected")


def _as_float(value: object) -> float:
    if isinstance(value, bool):
        raise AnthropicWireError(400, "Float value expected")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError as exc:
            raise AnthropicWireError(400, "Float value expected") from exc
    raise AnthropicWireError(400, "Float value expected")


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
