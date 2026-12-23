"""
Arena WebSocket endpoint for Route Arena "Ghost Mode" probes.

Multiplexes concurrent LLM probes over a single WebSocket connection
with semaphore-throttled upstream access. All requests use
``is_arena=True`` to completely bypass StateBus emissions,
``budgets.report()``, and ReplaySink recording.

Protocol
--------
Client sends a JSON ``start`` message containing the
``ArenaStartPayload`` fields. The server validates the target
routes, launches probes with ``asyncio.Semaphore`` throttling, and
streams results back as JSON messages. A later ``cancel`` message
sets a cancellation flag and cancels in-flight probes:

    started  → confirms valid routes
    pacing   → route is waiting for a rate-limit window
    meta     → TTFT measurement for a route
    chunk    → streaming text delta for a route
    done     → final metrics for a streaming route
    response → full response for a non-streaming route
    error    → per-route error
    cancelled → sweep was cancelled by the client
    all_done → all probes complete
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
from contextlib import suppress

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from kernel.clock import deadline_in, duration, now_mono
from kernel.identity import (
    ModelName,
    ProviderName,
    RouteKey,
    SessionId,
    TenantId,
    new_request_id,
)
from kernel.types import (
    CanonicalRequest,
    Content,
    Message,
    ResponseFormatText,
    SamplingParams,
    ToolChoiceAuto,
    WorkloadClass,
)

log = logging.getLogger(__name__)
router = APIRouter()

ARENA_TENANT = TenantId("arena-debug")
ARENA_SESSION = SessionId("arena-session")


class ArenaStartPayload(BaseModel):
    prompt: str
    system_prompt: str = ""
    target_routes: list[str]
    max_concurrent: int = Field(default=5, ge=1, le=50)
    stream: bool = True
    temperature: float = 0.7
    max_tokens: int = 1024


async def _receive_cancel(websocket: WebSocket, cancel_event: asyncio.Event) -> None:
    try:
        while True:
            raw_msg = await websocket.receive_text()
            try:
                msg = json.loads(raw_msg)
            except json.JSONDecodeError:
                continue
            if msg.get("type") == "cancel":
                cancel_event.set()
                return
    except WebSocketDisconnect:
        cancel_event.set()


@router.websocket("/ws/arena")
async def arena_ws(websocket: WebSocket) -> None:
    admin_token = getattr(websocket.app.state.settings.admin, "token", "")
    require_token = getattr(
        getattr(websocket.app.state.settings, "admin", None), "require_token", True
    )
    auth_protocol: str | None = None
    if admin_token:
        protocols = websocket.headers.get("sec-websocket-protocol", "").split(",")
        auth_protocol = next(
            (p.strip() for p in protocols if p.strip().startswith("conduit-auth-")),
            None,
        )
        expected_protocol = f"conduit-auth-{admin_token}"
        if not auth_protocol or not hmac.compare_digest(auth_protocol, expected_protocol):
            await websocket.close(code=1008)
            return
    elif require_token:
        # P8/S3: fail-closed — previously an unset token accepted anonymously.
        await websocket.close(code=1008)
        return
    await websocket.accept(subprotocol=auth_protocol)
    lifecycle = websocket.app.state.lifecycle
    state = websocket.app.state.state_layer

    try:
        raw_msg = await websocket.receive_text()
        msg = json.loads(raw_msg)
        if msg.get("type") != "start":
            await websocket.send_json({"type": "error", "message": "Expected 'start' message"})
            return

        payload = ArenaStartPayload(**msg)
        valid_routes = [
            RouteKey(r)
            for r in payload.target_routes
            if state.registry.get(RouteKey(r)) is not None
        ]

        cancel_event = asyncio.Event()
        cancel_task = asyncio.create_task(_receive_cancel(websocket, cancel_event))

        await websocket.send_json(
            {
                "type": "started",
                "routes": [str(r) for r in valid_routes],
                "count": len(valid_routes),
            }
        )

        sem = asyncio.Semaphore(payload.max_concurrent)
        tasks: list[asyncio.Task] = []

        async def run_probe(route_key: RouteKey) -> None:
            async with sem:
                if cancel_event.is_set():
                    return

                req_id = new_request_id()
                now = now_mono()
                provider_str, model_str = str(route_key).split("/", 1)
                provider = ProviderName(provider_str)

                headroom = state.rates.headroom(provider)
                if headroom <= 0.05:
                    with suppress(Exception):
                        await websocket.send_json(
                            {
                                "type": "pacing",
                                "route": str(route_key),
                                "message": "Waiting for rate limit window...",
                            }
                        )

                req = CanonicalRequest(
                    id=req_id,
                    tenant=ARENA_TENANT,
                    session=ARENA_SESSION,
                    received_at=now,
                    deadline=deadline_in(duration(120.0)),
                    system=(
                        Content.text(payload.system_prompt)
                        if payload.system_prompt
                        else Content.empty()
                    ),
                    messages=(Message(role="user", content=Content.text(payload.prompt)),),
                    tools=(),
                    tool_choice=ToolChoiceAuto(),
                    response_format=ResponseFormatText(),
                    sampling=SamplingParams(
                        max_tokens=payload.max_tokens,
                        temperature=payload.temperature,
                    ),
                    stream=payload.stream,
                    requested_model=ModelName(model_str),
                    requested_provider=provider,
                    workload=WorkloadClass.PROBE,
                    bypass_cache=True,
                    bypass_fast_path=True,
                    is_arena=True,
                )

                start_time = time.perf_counter()
                ttft: float | None = None

                try:
                    if payload.stream:
                        stream_res = await lifecycle.serve_stream(req)
                        async for chunk in stream_res.chunks:
                            if cancel_event.is_set():
                                break
                            if ttft is None and chunk.content_delta:
                                ttft = (time.perf_counter() - start_time) * 1000
                                with suppress(Exception):
                                    await websocket.send_json(
                                        {
                                            "type": "meta",
                                            "route": str(route_key),
                                            "ttft_ms": round(ttft, 2),
                                        }
                                    )
                            if chunk.content_delta:
                                with suppress(Exception):
                                    await websocket.send_json(
                                        {
                                            "type": "chunk",
                                            "route": str(route_key),
                                            "delta": chunk.content_delta,
                                        }
                                    )

                        if cancel_event.is_set():
                            if hasattr(stream_res.chunks, "aclose"):
                                with suppress(Exception):
                                    await stream_res.chunks.aclose()
                            return

                        final_res = await stream_res.finalize.get()
                        with suppress(Exception):
                            await websocket.send_json(
                                {
                                    "type": "done",
                                    "route": str(route_key),
                                    "latency_ms": round(
                                        (time.perf_counter() - start_time) * 1000,
                                        2,
                                    ),
                                    "prompt_tokens": final_res.response.prompt_tokens,
                                    "completion_tokens": final_res.response.completion_tokens,
                                    "cost_usd": final_res.response.cost_usd,
                                    "finish_reason": final_res.response.finish_reason,
                                }
                            )
                    else:
                        if cancel_event.is_set():
                            return
                        sync_res = await lifecycle.serve(req)
                        with suppress(Exception):
                            await websocket.send_json(
                                {
                                    "type": "response",
                                    "route": str(route_key),
                                    "content": sync_res.response.content.text_only(),
                                    "latency_ms": round(
                                        (time.perf_counter() - start_time) * 1000,
                                        2,
                                    ),
                                    "prompt_tokens": sync_res.response.prompt_tokens,
                                    "completion_tokens": sync_res.response.completion_tokens,
                                    "cost_usd": sync_res.response.cost_usd,
                                    "finish_reason": sync_res.response.finish_reason,
                                }
                            )

                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    err_cls = getattr(getattr(exc, "cause", exc), "cls", None)
                    with suppress(Exception):
                        await websocket.send_json(
                            {
                                "type": "error",
                                "route": str(route_key),
                                "error_class": err_cls.value if err_cls else "unknown",
                                "message": getattr(exc, "detail", str(exc)),
                                "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
                            }
                        )

        for route_key in valid_routes:
            if cancel_event.is_set():
                break
            tasks.append(asyncio.create_task(run_probe(route_key), name=f"arena-{route_key}"))

        try:
            while tasks:
                done, pending = await asyncio.wait(
                    tasks,
                    return_when=asyncio.FIRST_COMPLETED,
                    timeout=0.5,
                )
                for task in done:
                    tasks.remove(task)
                    if not task.cancelled() and task.exception():
                        log.debug("Arena task exception: %s", task.exception())

                if cancel_event.is_set() and pending:
                    for task in pending:
                        task.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    break

            if not cancel_event.is_set():
                with suppress(Exception):
                    await websocket.send_json({"type": "all_done"})

        finally:
            cancel_event.set()
            cancel_task.cancel()
            with suppress(asyncio.CancelledError):
                await cancel_task

    except WebSocketDisconnect:
        pass
    except Exception as exc:
        log.exception("Arena WebSocket fatal error")
        with suppress(Exception):
            await websocket.send_json({"type": "fatal_error", "message": str(exc)})
