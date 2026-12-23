from __future__ import annotations

import asyncio
import hmac
import logging
import time

import orjson
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from state.wire import StateLayer
from telemetry.dashboard import DashboardBroadcaster

log = logging.getLogger(__name__)
router = APIRouter()

_SEND_TIMEOUT_S = 0.010
_ADMIN_TOKEN_REF = [""]


def set_admin_token(token: str) -> None:
    _ADMIN_TOKEN_REF[0] = token


def _admin_auth(websocket: WebSocket) -> tuple[str, bool]:
    """(expected_token, require_token) for this app instance.

    Reads app.state.settings when present; falls back to the legacy
    set_admin_token() module ref for thin test apps. Default is
    require_token=True — fail-closed when unconfigured (P8/S3).
    """
    settings = getattr(websocket.app.state, "settings", None)
    admin_cfg = getattr(settings, "admin", None)
    token = getattr(admin_cfg, "token", "") or _ADMIN_TOKEN_REF[0] or ""
    require = getattr(admin_cfg, "require_token", True)
    return token, bool(require)


@router.websocket("/ws/state")
async def state_stream(websocket: WebSocket) -> None:
    auth_protocol = _auth_protocol(websocket)
    await websocket.accept(subprotocol=auth_protocol)

    # P8/S3: fail-closed. Previously this failed OPEN when the token was
    # unset (`if admin_token:` skipped validation entirely).
    admin_token, require_token = _admin_auth(websocket)
    if admin_token:
        expected_protocol = f"conduit-auth-{admin_token}"
        if not auth_protocol or not hmac.compare_digest(auth_protocol, expected_protocol):
            await websocket.close(code=1008)
            return
    elif require_token:
        await websocket.close(code=1008)
        return

    broadcaster: DashboardBroadcaster = websocket.app.state.dashboard_broadcaster
    queue = broadcaster.register()

    try:
        while True:
            try:
                payload = await queue.get()
            except asyncio.TimeoutError:
                continue
            try:
                await asyncio.wait_for(websocket.send_bytes(payload), timeout=_SEND_TIMEOUT_S)
            except asyncio.TimeoutError:
                break
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        log.debug("Dashboard stream closed: %s", exc)
    finally:
        broadcaster.unregister(queue)


@router.websocket("/ws/live")
async def live_stream(websocket: WebSocket) -> None:
    """Live telemetry firehose: streams every Outcome in real-time.

    Taps directly into StateBus.subscribe() to deliver per-request outcomes
    (success/fail, latency, route, error, cost) without polling or aggregation.

    P8/S3: this endpoint previously accepted ANY connection and streamed
    request IDs, routes, tenants and costs unauthenticated. It now enforces
    the same admin token as /ws/state (fail-closed when unconfigured).
    """
    admin_token, require_token = _admin_auth(websocket)
    auth_protocol = _auth_protocol(websocket)
    authorized = (
        bool(admin_token)
        and auth_protocol is not None
        and hmac.compare_digest(auth_protocol, f"conduit-auth-{admin_token}")
    ) or (not admin_token and not require_token)
    if not authorized:
        await websocket.close(code=1008)
        return
    await websocket.accept(subprotocol=auth_protocol)
    state: StateLayer = websocket.app.state.state_layer

    try:
        async for outcome in state.bus.subscribe():
            # Fetch route object for curated IQ without triggering a full snapshot
            route_obj = state.registry.get(outcome.route)
            iq_c = route_obj.iq_curated if route_obj else 0

            payload = {
                "id": str(outcome.request_id),
                # Wall-clock epoch seconds — browser sorts these correctly as timestamps.
                # outcome.at is monotonic (seconds since boot), not epoch time.
                "ts": time.time(),
                "route": str(outcome.route),
                "workload": outcome.workload.value,
                "succ": outcome.succeeded,
                "err": outcome.error_class,
                "lat": round(outcome.latency_s, 3),
                "tok": outcome.prompt_tokens + outcome.completion_tokens,
                "cost": round(outcome.cost_usd, 5),
                "bill": outcome.bill_tenant,
                "iq_c": iq_c,
            }
            await websocket.send_text(orjson.dumps(payload).decode("utf-8"))
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        log.debug("Live stream closed: %s", exc)


def _auth_protocol(websocket: WebSocket) -> str | None:
    protocols = websocket.headers.get("sec-websocket-protocol", "").split(",")
    return next((p.strip() for p in protocols if p.strip().startswith("conduit-auth-")), None)
