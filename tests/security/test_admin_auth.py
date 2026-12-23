"""P8/S3 — admin surface security tests.

Covers: HTTP admin auth (require_admin), the settings validator bypass fix,
fail-closed WebSocket behavior for /ws/state and /ws/live, and a structural
guarantee that every HTTP route on the admin router is protected.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import edge.admin.auth as auth_mod
from edge.admin.auth import require_admin
from edge.admin.router import router as admin_router
from edge.admin.router import ws_router
from edge.dashboard import websocket as dash_ws
from ops.settings import AdminSettings

TOKEN = "unit-test-admin-token-0123456789abcdef"  # >= 24 chars


@pytest.fixture(autouse=True)
def _reset_legacy_token_ref() -> None:
    """set_admin_token() mutates a process-global list; isolate tests by
    clearing it (mutate in place — auth.py reads through the module)."""
    dash_ws._ADMIN_TOKEN_REF[0] = ""


def _mini_app(token: str | None, require_token: bool = True) -> TestClient:
    """A minimal app exposing one route guarded by the real dependency."""
    app = FastAPI()
    app.state.settings = SimpleNamespace(
        admin=SimpleNamespace(token=token or "", require_token=require_token)
    )

    @app.get("/protected", dependencies=[Depends(require_admin)])
    async def protected() -> dict[str, str]:
        return {"ok": "1"}

    return TestClient(app)


class TestRequireAdminHTTP:
    def test_401_without_token(self) -> None:
        client = _mini_app(TOKEN)
        r = client.get("/protected")
        assert r.status_code == 401
        assert r.headers["WWW-Authenticate"] == "Bearer"

    def test_401_wrong_token(self) -> None:
        client = _mini_app(TOKEN)
        assert client.get("/protected", headers={"X-Admin-Token": "wrong"}).status_code == 401
        assert (
            client.get(
                "/protected", headers={"Authorization": "Bearer wrong-token-value-123456"}
            ).status_code
            == 401
        )

    def test_401_token_on_wrong_scheme(self) -> None:
        client = _mini_app(TOKEN)
        r = client.get("/protected", headers={"Authorization": f"Basic {TOKEN}"})
        assert r.status_code == 401

    def test_200_bearer(self) -> None:
        client = _mini_app(TOKEN)
        r = client.get("/protected", headers={"Authorization": f"Bearer {TOKEN}"})
        assert r.status_code == 200

    def test_200_x_admin_token(self) -> None:
        client = _mini_app(TOKEN)
        r = client.get("/protected", headers={"X-Admin-Token": TOKEN})
        assert r.status_code == 200

    def test_503_when_unconfigured(self) -> None:
        # No settings, no legacy token -> fail closed, not open.
        app = FastAPI()

        @app.get("/protected", dependencies=[Depends(require_admin)])
        async def protected() -> dict[str, str]:
            return {"ok": "1"}

        client = TestClient(app)
        assert client.get("/protected").status_code == 503

    def test_explicit_opt_out_is_honored(self) -> None:
        client = _mini_app(None, require_token=False)
        assert client.get("/protected").status_code == 200

    def test_uses_constant_time_compare(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[tuple[object, ...]] = []
        real = auth_mod.hmac.compare_digest

        def spy(a: object, b: object) -> bool:
            calls.append((a, b))
            return real(a, b)  # type: ignore[arg-type]

        monkeypatch.setattr(auth_mod.hmac, "compare_digest", spy)
        client = _mini_app(TOKEN)
        client.get("/protected", headers={"X-Admin-Token": TOKEN})
        assert len(calls) >= 1


class TestSettingsValidator:
    def test_short_token_rejected(self) -> None:
        # The validator exists; S3 removed the os.getenv bypass that let
        # CONDUIT_ADMIN_TOKEN=123 reach the router unvalidated.
        with pytest.raises(ValueError, match=">= 24 chars"):
            AdminSettings(token="123")

    def test_strong_token_accepted(self) -> None:
        assert AdminSettings(token=TOKEN).token == TOKEN


class TestWsFailClosed:
    def test_state_stream_closes_when_unconfigured(self) -> None:
        app = FastAPI()
        app.include_router(dash_ws.router)
        client = TestClient(app)
        # state_stream accepts the handshake, then closes 1008 — observable
        # on the next receive, not at connect.
        with (
            client.websocket_connect("/ws/state") as ws,
            pytest.raises(WebSocketDisconnect) as exc_info,
        ):  # noqa: E501
            ws.receive_text()
        assert exc_info.value.code == 1008

    def test_state_stream_rejects_wrong_token(self) -> None:
        dash_ws.set_admin_token(TOKEN)
        app = FastAPI()
        app.include_router(dash_ws.router)
        client = TestClient(app)
        with (
            client.websocket_connect("/ws/state", subprotocols=["conduit-auth-nope"]) as ws,
            pytest.raises(WebSocketDisconnect) as exc_info,
        ):
            ws.receive_text()
        assert exc_info.value.code == 1008

    def test_live_stream_rejects_unauthenticated(self) -> None:
        # P8/S3: /ws/live previously accepted ANY connection. It closes
        # BEFORE accept, so the handshake itself is refused.
        app = FastAPI()
        app.include_router(dash_ws.router)
        client = TestClient(app)
        with pytest.raises(WebSocketDisconnect):
            client.websocket_connect("/ws/live").__enter__()


class TestAdminRouterStructure:
    def test_admin_router_carries_auth_dependency(self) -> None:
        router_deps = {d.dependency for d in admin_router.dependencies}
        assert require_admin in router_deps

    def test_admin_http_rejects_end_to_end(self) -> None:
        # End-to-end through the real admin router: 401 without a token
        # (the dependency runs before the endpoint touches state_layer).
        app = FastAPI()
        app.state.settings = SimpleNamespace(admin=SimpleNamespace(token=TOKEN, require_token=True))
        app.include_router(admin_router)
        client = TestClient(app)
        r = client.get("/admin/health")
        assert r.status_code == 401

    def test_ws_router_is_unguarded_by_design(self) -> None:
        # WS routes cannot carry Request-typed dependencies; they mount on
        # ws_router and self-enforce the token check in-endpoint (fail-closed
        # tests above prove the enforcement).
        assert not ws_router.dependencies
