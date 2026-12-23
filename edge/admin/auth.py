"""
Admin authentication for the HTTP /admin surface.

P8/S3: the admin router previously shipped with NO auth dependency —
``GET /admin/state`` and ``POST /admin/discovery/refresh`` were callable by
anyone with network reach to the port. The WebSocket admin routes checked a
token, but failed OPEN when the token was unset.

``require_admin`` is attached at the router level for HTTP admin routes.
WebSocket routes cannot carry ``Request``-typed dependencies; they enforce
the equivalent check in-endpoint (see arena.py / dashboard/websocket.py).

Fail-closed rule: when the admin token is unset and ``require_token`` is
true (the default), the surface is treated as unconfigured — the dependency
returns 503 and WS handlers close the connection. The app factory only
mounts the admin router when a token exists, so 503 here is a belt-and-
braces invariant, never the intended path.
"""

from __future__ import annotations

import hmac

from fastapi import HTTPException, Request, status

from edge.dashboard import websocket as _dashboard_ws

__all__ = ["admin_token_for", "require_admin"]


def admin_token_for(request: Request) -> str:
    """The expected admin token for this app instance.

    Reads ``app.state.settings.admin.token`` (set by the app factory).
    Falls back to the legacy ``set_admin_token`` module ref only when
    settings are absent (thin test apps).
    """
    settings = getattr(request.app.state, "settings", None)
    token = getattr(getattr(settings, "admin", None), "token", "") or ""
    if not token:
        # Legacy fallback for apps configured via set_admin_token() only.
        # Read through the module so test patches of the ref are visible.
        token = _dashboard_ws._ADMIN_TOKEN_REF[0] or ""
    return token


def require_admin(request: Request) -> None:
    """Router-level dependency: constant-time admin token check.

    Accepts ``Authorization: Bearer <token>`` or ``X-Admin-Token``.
    Raises 401 (with ``WWW-Authenticate: Bearer``) on failure and 503 when
    the admin surface is unconfigured — UNLESS the operator explicitly set
    ``admin.require_token = False`` (the only fail-open path, and it must
    be an explicit settings opt-out, never an accident of omission).
    """
    settings = getattr(request.app.state, "settings", None)
    admin_cfg = getattr(settings, "admin", None)
    expected = admin_token_for(request)
    if not expected:
        if getattr(admin_cfg, "require_token", True) is False:
            return  # explicit insecure opt-out in settings
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Admin surface unconfigured (admin token missing).",
        )

    provided = request.headers.get("x-admin-token")
    if provided is None:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            provided = auth[7:].strip()

    if provided is None or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            detail="Invalid admin token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
