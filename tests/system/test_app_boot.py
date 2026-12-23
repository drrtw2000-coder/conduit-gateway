"""System + smoke tests: boot the full app via FastAPI TestClient (offline).

These exercise the *complete* stack — lifespan, middleware chain, routers,
state layer, lifecycle wiring — without touching any real provider network.
Provider discovery is disabled by booting with an empty ``providers.yaml`` so
the suite stays fast and deterministic.

Scope covered here:
  * Smoke     — liveness (/healthz), health (/health), OpenAPI schema.
  * System    — full-stack boot, graceful handling of a request with no routes,
                admin router mount/unmount behaviour.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from edge.app import create_app
from ops.settings import AdminSettings, HttpSettings, Settings, StorageSettings


def _offline_settings(tmp_path, *, admin_token: str = "") -> Settings:
    config_dir = tmp_path / "config"
    data_dir = tmp_path / "data"
    config_dir.mkdir()
    data_dir.mkdir()

    (config_dir / "providers.yaml").write_text(
        "providers: {}\nkeyed_models: {}\n", encoding="utf-8"
    )
    (config_dir / "capabilities.yaml").write_text(
        "defaults:\n"
        "  capabilities: [CHAT, STREAMING]\n"
        "  advertised_context: 32000\n"
        "  honest_context: 16000\n"
        "  adapter: fake\n"
        "  iq: 50\n"
        "  input_per_1m_usd: 0\n"
        "  output_per_1m_usd: 0\n"
        "rules: []\n",
        encoding="utf-8",
    )

    return Settings(
        http=HttpSettings(max_body_bytes=10 * 1024 * 1024, request_timeout_s=5.0),
        storage=StorageSettings(data_dir=data_dir, config_dir=config_dir),
        admin=AdminSettings(token=admin_token),
    )


# ---------------------------------------------------------------------------
# Smoke tests — fast, high-level "is it alive" checks
# ---------------------------------------------------------------------------


def test_liveness_probe_is_ok(tmp_path):
    app = create_app(_offline_settings(tmp_path))
    with TestClient(app) as client:
        resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_health_endpoint_reports_ok(tmp_path):
    app = create_app(_offline_settings(tmp_path))
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert isinstance(body["routes"], int)
    assert isinstance(body["state_version"], int)


def test_openapi_schema_exposes_chat_completions(tmp_path):
    app = create_app(_offline_settings(tmp_path))
    with TestClient(app) as client:
        resp = client.get("/openapi.json")
    assert resp.status_code == 200
    paths = resp.json()["paths"]
    assert "/v1/chat/completions" in paths


# ---------------------------------------------------------------------------
# System tests — full-stack boot + graceful behaviour
# ---------------------------------------------------------------------------


def test_full_stack_boots_without_network(tmp_path):
    """Lifespan wires every top-level component without hitting the network."""
    app = create_app(_offline_settings(tmp_path))
    with TestClient(app) as client:
        state = client.app.state
        # Critical subsystems present after boot
        assert state.state_layer is not None
        assert state.brain is not None
        assert state.lifecycle is not None
        assert state.background is not None
        assert state.capability_prober is not None
        assert state.dashboard_broadcaster is not None
        # CORS sits OUTER to Admission (the verified middleware invariant)
        classes = [m.cls for m in app.user_middleware]
        from fastapi.middleware.cors import CORSMiddleware

        from edge.middleware.admission import AdmissionMiddleware

        assert classes.index(CORSMiddleware) < classes.index(AdmissionMiddleware)


def test_chat_request_with_no_routes_is_graceful(tmp_path):
    """A well-formed chat request with no usable routes must not 500."""
    app = create_app(_offline_settings(tmp_path))
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "fake/model",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
            },
        )
    # No unhandled server error, and it must not erroneously "succeed".
    assert resp.status_code >= 400
    assert resp.status_code != 500


# ---------------------------------------------------------------------------
# Sanity tests — targeted behavioural checks of critical config switches
# ---------------------------------------------------------------------------


def test_admin_router_mounts_when_token_present(tmp_path, monkeypatch):
    monkeypatch.delenv("CONDUIT_ADMIN_TOKEN", raising=False)
    app = create_app(_offline_settings(tmp_path, admin_token="a" * 32))
    with TestClient(app) as client:
        resp = client.get("/admin/health", headers={"Authorization": "Bearer " + "a" * 32})
    assert resp.status_code == 200


def test_admin_router_not_mounted_without_token(tmp_path, monkeypatch):
    monkeypatch.delenv("CONDUIT_ADMIN_TOKEN", raising=False)
    app = create_app(_offline_settings(tmp_path, admin_token=""))
    with TestClient(app) as client:
        resp = client.get("/admin/health")
    # Router was never mounted -> 404, not an auth error.
    assert resp.status_code == 404
