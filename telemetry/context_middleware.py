from __future__ import annotations

from starlette.types import ASGIApp, Receive, Scope, Send

from kernel.identity import DEFAULT_TENANT, RequestId, SessionId, TenantId
from telemetry.context import RequestContext, clear_context, set_context

__all__ = ["ContextPropagationMiddleware"]


class ContextPropagationMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return

        state = scope.setdefault("state", {})
        ctx = RequestContext(
            request_id=RequestId(str(state.get("request_id", "unknown"))),
            tenant=TenantId(str(state.get("tenant", DEFAULT_TENANT))),
            session=SessionId(str(state.get("session", ""))),
        )
        token = set_context(ctx)
        try:
            await self.app(scope, receive, send)
        finally:
            clear_context(token)
