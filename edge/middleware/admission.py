from __future__ import annotations

import hmac
from typing import Annotated, cast

from fastapi import Depends, Request, status
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from edge.middleware.backpressure import BackpressureState
from kernel.identity import DEFAULT_TENANT, TenantId
from state.wire import StateLayer

_TENANT_KEYS_REF: list[dict[str, TenantId]] = [{}]


def load_tenant_keys(mapping: dict[str, str]) -> None:
    _TENANT_KEYS_REF[0] = {k: TenantId(v) for k, v in mapping.items()}


class AdmissionMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        # P8/B2: per-app-instance gate. A module-level singleton shared one
        # in-flight gauge across every app instance in the process — two
        # apps under test (or a future worker/preview split) would corrupt
        # each other's counters and 503 each other.
        self._backpressure = BackpressureState()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if (
            path.startswith("/admin")
            or path.startswith("/dashboard")
            or path in ("/health", "/healthz", "/readyz")
        ):
            await self.app(scope, receive, send)
            return

        tenant = _resolve_tenant_from_headers(scope)
        if tenant is None:
            response = JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "Invalid API key"},
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, send)
            return

        # T5-B: Backpressure admission gate. Reject when the system is
        # approaching saturation, before any Brain scoring or upstream work.
        # This replaces the point-in-time provider-capacity check: rather than
        # admit a stampede that then blocks on budget semaphores, we reject at
        # the gate (early and cheap). The slot is released in the `finally`
        # below on every exit path (including the early returns below).
        if not await self._backpressure.try_admit():
            response = JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"detail": "Gateway saturated. Try again later."},
                headers={"Retry-After": "5"},
            )
            await response(scope, receive, send)
            return

        try:
            state: StateLayer = scope["app"].state.state_layer

            # Point-in-time provider-capacity check (retained): reject when no
            # provider currently has budget. Cheap and complements the
            # in-flight counter above.
            providers = {s.route.provider for s in state.bus.snapshot().routes}
            if providers and not any(state.budgets.has_capacity(p) for p in providers):
                response = JSONResponse(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    content={"detail": "Gateway saturated. Try again later."},
                    headers={"Retry-After": "5"},
                )
                await response(scope, receive, send)
                return

            policy = state.tenants.policy(tenant)
            usage = state.tenants.usage_today(tenant)

            # ARCHITECTURAL FIX: Enforce per-tenant RPM/TPM limits to prevent burst DoS
            if policy.rpm_limit and usage.requests_this_minute >= policy.rpm_limit:
                response = JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={"detail": f"Tenant RPM limit ({policy.rpm_limit}) exceeded."},
                    headers={"Retry-After": "60"},
                )
                await response(scope, receive, send)
                return

            if policy.tpm_limit and usage.tokens_this_minute >= policy.tpm_limit:
                response = JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={"detail": f"Tenant TPM limit ({policy.tpm_limit}) exceeded."},
                    headers={"Retry-After": "60"},
                )
                await response(scope, receive, send)
                return

            if usage.cost_today_usd >= policy.max_cost_per_day_usd:
                response = JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={"detail": "Tenant daily budget exhausted."},
                )
                await response(scope, receive, send)
                return

            headers = _headers(scope.get("headers", []))
            if policy.require_session_id and b"x-session-id" not in headers:
                response = JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"detail": "X-Session-Id header required for this tenant."},
                )
                await response(scope, receive, send)
                return

            scope.setdefault("state", {})
            scope["state"]["tenant"] = tenant
            await self.app(scope, receive, send)
        finally:
            await self._backpressure.release()


async def resolve_tenant(request: Request) -> TenantId:
    tenant = request.scope["state"].get("tenant", DEFAULT_TENANT)
    return cast(TenantId, tenant)


async def admit_request(
    request: Request,
    tenant: Annotated[TenantId, Depends(resolve_tenant)],
) -> None:
    request.state.tenant = tenant


def _resolve_tenant_from_headers(scope: Scope) -> TenantId | None:
    """Resolve the tenant from the Authorization header.

    Intentional open-gateway fallback semantics:
    - Bearer token matching a key loaded via :func:`load_tenant_keys`
      (tenants.yaml ``api_keys``) -> that tenant.
    - Any other token (or no auth at all) -> DEFAULT_TENANT with its
      restrictive policy (public providers, low budget, RPM/TPM caps).
    """
    headers = _headers(scope.get("headers", []))
    auth = _decode(headers.get(b"authorization"))
    if not auth or not auth.startswith("Bearer "):
        return DEFAULT_TENANT
    token = auth[7:].strip()
    for key_token, tenant_id in _TENANT_KEYS_REF[0].items():
        if hmac.compare_digest(token, key_token):
            return tenant_id
    return DEFAULT_TENANT


def _headers(raw_headers: list[tuple[bytes, bytes]]) -> dict[bytes, bytes]:
    out: dict[bytes, bytes] = {}
    for name, value in raw_headers:
        out[name.lower()] = value
    return out


def _decode(raw: bytes | None) -> str:
    if raw is None:
        return ""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return ""
