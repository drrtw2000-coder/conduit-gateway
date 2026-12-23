from __future__ import annotations

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace

from fastapi.testclient import TestClient

from edge.app import create_app
from edge.dashboard import websocket as dashboard_ws
from edge.frontends.openai import (
    _translate_oai_messages,
    _translate_response_format,
    _translate_sampling,
)
from kernel.identity import ModelName, ProviderName, RouteKey
from kernel.types import (
    BetaPosterior,
    Capability,
    CircuitState,
    CircuitStatus,
    Content,
    CostModel,
    Message,
    ResponseFormatJsonObject,
    ResponseFormatJsonSchema,
    ResponseFormatText,
    Route,
    RouteSnapshot,
    RouteState,
    SamplingParams,
)
from ops.settings import AdminSettings, HttpSettings, Settings, StorageSettings
from state.tenants import InMemoryTenantRegistry


@dataclass
class _FakeLifecycle:
    called: bool = False

    async def serve(self, request):
        self.called = True
        raise AssertionError("lifecycle should not be called")

    async def serve_stream(self, request):
        self.called = True
        raise AssertionError("lifecycle should not be called")


class _NoCapacityBudgets:
    def has_capacity(self, provider) -> bool:
        return False


class _FakeState:
    def __init__(self) -> None:
        route = Route(
            key=RouteKey("fake/model"),
            provider=ProviderName("fake"),
            model=ModelName("model"),
            capabilities=Capability.CHAT | Capability.STREAMING,
            advertised_context=32_000,
            honest_context=16_000,
            adapter_name="fake",
            iq_curated=50,
            cost=CostModel.free(),
        )
        state = RouteState(
            circuit=CircuitStatus(
                state=CircuitState.CLOSED,
                open_until=None,
                reason=None,
                consecutive_opens=0,
                last_close_attempt=None,
            ),
            success_posterior=BetaPosterior.prior(),
            latency_ewma_s=0.0,
            latency_p95_s=0.0,
            last_event_at=None,
            iq_observed=None,
            iq_variance=None,
            workload_iq={},
            consecutive_failures=0,
        )
        snap = SimpleNamespace(routes=(RouteSnapshot(route, state),))
        self.bus = SimpleNamespace(snapshot=lambda: snap)
        self.budgets = _NoCapacityBudgets()
        self.tenants = InMemoryTenantRegistry({})


def _settings(tmp_path):
    config_dir = tmp_path / "config"
    data_dir = tmp_path / "data"
    config_dir.mkdir()
    data_dir.mkdir()
    provider_text = "providers: {}\nkeyed_models: {}\n"
    (config_dir / "providers.yaml").write_text(provider_text, encoding="utf-8")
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
        http=HttpSettings(max_body_bytes=10, request_timeout_s=5.0),
        storage=StorageSettings(data_dir=data_dir, config_dir=config_dir),
        admin=AdminSettings(token=""),
    )


def test_blast_door_rejects_oversized_body_before_router(tmp_path):
    app = create_app(_settings(tmp_path))
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", content=b"x" * 11)

    assert response.status_code == 413
    assert response.text == "Payload Too Large"


def test_admission_rejects_saturated_gateway_before_body_parse_and_lifecycle(tmp_path):
    app = create_app(_settings(tmp_path))
    lifecycle = _FakeLifecycle()
    with TestClient(app) as client:
        client.app.state.state_layer = _FakeState()
        client.app.state.lifecycle = lifecycle
        response = client.post(
            "/v1/chat/completions",
            content="not-json",
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 503
    assert not lifecycle.called


def test_dashboard_websocket_accepts_unauthenticated_connections(tmp_path):
    dashboard_ws.set_admin_token("secret-token-for-tests")
    app = create_app(_settings(tmp_path))

    class _FakeBroadcaster:
        def register(self):
            return asyncio.Queue()

        def unregister(self, _queue):
            return None

    with TestClient(app) as client:
        client.app.state.dashboard_broadcaster = _FakeBroadcaster()
        with client.websocket_connect("/ws/state?token=ignored"):
            pass


def test_openai_wire_translation_is_pure():
    system, messages = _translate_oai_messages(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        ]
    )
    assert system == Content.text("sys")
    assert messages == (Message(role="user", content=Content.text("hi")),)

    assert isinstance(_translate_response_format({"type": "json_object"}), ResponseFormatJsonObject)
    schema_body = {
        "type": "json_schema",
        "json_schema": {"name": "x", "schema": {"type": "object"}},
    }
    assert isinstance(_translate_response_format(schema_body), ResponseFormatJsonSchema)
    assert isinstance(_translate_response_format({}), ResponseFormatText)

    sampling_body = {
        "max_tokens": 7,
        "temperature": "0.2",
        "stop": ["END"],
        "seed": 3,
    }
    sampling = _translate_sampling(sampling_body)
    assert sampling == SamplingParams(
        max_tokens=7,
        temperature=0.2,
        top_p=None,
        stop=("END",),
        seed=3,
    )


def test_admission_middleware_bypasses_admin_and_health_routes(tmp_path):
    settings = _settings(tmp_path)
    settings.admin.token = "secret-token-for-tests"
    app = create_app(settings)

    class _FakeSaturatedState(_FakeState):
        def __init__(self) -> None:
            super().__init__()
            original_snap = self.bus.snapshot()
            self.bus.snapshot = lambda: SimpleNamespace(
                routes=original_snap.routes,
                state_version=1,
            )
            self.budgets = SimpleNamespace(has_capacity=lambda provider: False)

    with TestClient(app) as client:
        client.app.state.state_layer = _FakeSaturatedState()

        # 1. Saturated gateway does not block health endpoint
        response = client.get("/health")
        assert response.status_code == 200

        # 2. Saturated gateway and/or Admin Bearer token does not block admin endpoint
        response = client.get(
            "/admin/health", headers={"Authorization": "Bearer secret-token-for-tests"}
        )
        assert response.status_code == 200
