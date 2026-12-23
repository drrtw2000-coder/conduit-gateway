from __future__ import annotations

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
    ResponseFormat,
    ResponseFormatJsonObject,
    ResponseFormatText,
    Role,
    SamplingParams,
    ToolChoiceAuto,
)
from orchestration.lifecycle import Lifecycle
from orchestration.results import Result, StreamingResult

router = APIRouter()


_ALLOWED_ROLES = {"system", "user", "assistant", "tool"}


@router.post("/api/chat", response_model=None)
async def chat(
    request: Request,
    _admit: object = Depends(admit_request),
) -> StreamingResponse | dict[str, object]:
    lifecycle: Lifecycle = request.app.state.lifecycle
    tenant: TenantId = request.state.tenant
    deadline = request.state.deadline
    req_id = request.state.request_id
    body = await _read_json_body(request)

    model = _required_str(body, "model")
    system, messages = _translate_messages(body.get("messages", []))
    sampling = _translate_sampling(body)
    stream = _as_bool(body.get("stream", False))
    response_format: ResponseFormat
    if _as_bool(body.get("format", False)):
        response_format = ResponseFormatJsonObject()
    else:
        response_format = ResponseFormatText()

    canonical = CanonicalRequest(
        id=req_id,
        tenant=tenant,
        session=SessionId(request.headers.get("X-Session-Id", "")),
        received_at=now_mono(),
        deadline=deadline,
        system=system,
        messages=messages,
        tools=(),
        tool_choice=ToolChoiceAuto(),
        response_format=response_format,
        sampling=sampling,
        stream=stream,
        requested_model=ModelName(model),
        requested_provider=_optional_provider(request.headers.get("X-Conduit-Provider")),
    )

    if canonical.stream:
        stream_result: StreamingResult = await lifecycle.serve_stream(canonical)
        return StreamingResponse(
            _stream_ollama_ndjson(stream_result, model),
            media_type="application/x-ndjson",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    sync_result: Result = await lifecycle.serve(canonical)
    return _sync_ollama_response(sync_result, model)


def _translate_messages(raw_messages: object) -> tuple[Content, tuple[Message, ...]]:
    system = Content.empty()
    out: list[Message] = []
    for item in _dict_list(raw_messages):
        role = _required_str(item, "role")
        if role not in _ALLOWED_ROLES:
            raise OllamaWireError(400, f"Unsupported role: {role}")
        content = _as_str(item.get("content", ""))
        if role == "system":
            system = Content.text(content)
        else:
            out.append(Message(role=cast(Role, role), content=Content.text(content)))
    return system, tuple(out)


def _translate_sampling(body: dict[str, object]) -> SamplingParams:
    options = body.get("options")
    raw_options: dict[str, object] = options if isinstance(options, dict) else {}
    stop = raw_options.get("stop", body.get("stop", ()))
    stop_values: tuple[str, ...]
    if isinstance(stop, str):
        stop_values = (stop,)
    elif isinstance(stop, list):
        stop_values = tuple(_as_str(v) for v in stop)
    else:
        stop_values = ()
    return SamplingParams(
        max_tokens=_as_int(raw_options.get("num_predict", body.get("max_tokens", 4096))),
        temperature=_as_float(raw_options.get("temperature", body.get("temperature", 1.0))),
        top_p=_optional_float(raw_options.get("top_p", body.get("top_p"))),
        stop=stop_values,
        seed=_optional_int(raw_options.get("seed", body.get("seed"))),
    )


def _stream_ollama_ndjson(result: StreamingResult, requested_model: str) -> AsyncIterator[str]:
    async def _iter() -> AsyncIterator[str]:
        async for chunk in result.chunks:
            payload: dict[str, object] = {
                "model": requested_model,
                "created_at": "",
                "message": {"role": "assistant", "content": chunk.content_delta},
                "done": False,
            }
            if chunk.finish_reason:
                payload["done"] = True
                payload["done_reason"] = chunk.finish_reason
            yield f"{_ssep.dumps(payload)}\n"
        try:
            await result.finalize.get()
        except GatewayError as exc:
            err = {
                "model": requested_model,
                "done": True,
                "done_reason": "error",
                "error": exc.detail,
            }
            yield f"{_ssep.dumps(err)}\n"
            return
        except Exception as exc:
            err = {
                "model": requested_model,
                "done": True,
                "done_reason": "error",
                "error": str(exc),
            }
            yield f"{_ssep.dumps(err)}\n"
            return

        done = {"model": requested_model, "done": True, "done_reason": "stop"}
        yield f"{_ssep.dumps(done)}\n"

    return _iter()


def _sync_ollama_response(result: Result, requested_model: str) -> dict[str, object]:
    return {
        "model": requested_model,
        "created_at": "",
        "message": {"role": "assistant", "content": result.response.content.text_only()},
        "done": True,
        "done_reason": result.response.finish_reason,
        "total_duration": int(result.total_latency_s * 1_000_000_000),
        "prompt_eval_count": result.response.prompt_tokens,
        "eval_count": result.response.completion_tokens,
    }


class OllamaWireError(Exception):
    def __init__(self, status: int, message: str, error: str = "bad_request") -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.error = error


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
        raise OllamaWireError(400, "Invalid JSON body") from exc
    if not isinstance(body, dict):
        raise OllamaWireError(400, "Request body must be an object")
    return {str(k): v for k, v in body.items()}


def _required_str(mapping: dict[str, object], key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value:
        raise OllamaWireError(400, f"{key} is required")
    return value


def _as_str(value: object) -> str:
    return value if isinstance(value, str) else ""


def _as_int(value: object) -> int:
    if isinstance(value, bool):
        raise OllamaWireError(400, "Integer value expected")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError as exc:
            raise OllamaWireError(400, "Integer value expected") from exc
    raise OllamaWireError(400, "Integer value expected")


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    return _as_int(value)


def _as_float(value: object) -> float:
    if isinstance(value, bool):
        raise OllamaWireError(400, "Float value expected")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError as exc:
            raise OllamaWireError(400, "Float value expected") from exc
    raise OllamaWireError(400, "Float value expected")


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
