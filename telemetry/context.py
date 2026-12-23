from __future__ import annotations

import contextvars
from dataclasses import dataclass

from kernel.identity import RequestId, RouteKey, SessionId, TenantId
from kernel.types import WorkloadClass

__all__ = ["RequestContext", "clear_context", "get_context", "set_context"]


@dataclass(frozen=True, slots=True)
class RequestContext:
    request_id: RequestId
    tenant: TenantId
    session: SessionId
    workload: WorkloadClass | None = None
    route: RouteKey | None = None


_ctx_var: contextvars.ContextVar[RequestContext | None] = contextvars.ContextVar(
    "conduit_req_ctx",
    default=None,
)


def get_context() -> RequestContext | None:
    return _ctx_var.get()


def set_context(ctx: RequestContext) -> contextvars.Token[RequestContext | None]:
    return _ctx_var.set(ctx)


def clear_context(token: contextvars.Token[RequestContext | None]) -> None:
    _ctx_var.reset(token)
