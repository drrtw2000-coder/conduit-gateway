from __future__ import annotations

import asyncio
from contextlib import suppress
from types import SimpleNamespace

import orjson

from edge.dashboard import websocket as dashboard_ws
from edge.dashboard.websocket import state_stream
from kernel.identity import ModelName, ProviderName, RouteKey
from kernel.types import (
    BetaPosterior,
    Capability,
    CircuitState,
    CircuitStatus,
    CostModel,
    Outcome,
    Route,
    RouteState,
    WorkloadClass,
)
from state.bus import StateBus
from telemetry.dashboard import DashboardBroadcaster


def _route() -> Route:
    return Route(
        key=RouteKey("OpenAI/gpt-4o"),
        provider=ProviderName("OpenAI"),
        model=ModelName("gpt-4o"),
        capabilities=Capability.CHAT,
        advertised_context=128_000,
        honest_context=128_000,
        adapter_name="openai_compat",
        iq_curated=91,
        cost=CostModel.free(),
    )


def _state() -> RouteState:
    return RouteState(
        circuit=CircuitStatus(CircuitState.CLOSED, None, None, 0, None),
        success_posterior=BetaPosterior(alpha=8, beta=2),
        latency_ewma_s=0.125,
        latency_p95_s=0.2,
        last_event_at=None,
        iq_observed=90.0,
        iq_variance=1.0,
        workload_iq={},
        consecutive_failures=0,
    )


def _snapshot(version: int = 7):
    return SimpleNamespace(
        state_version=version,
        routes=(SimpleNamespace(route=_route(), state=_state()),),
    )


def test_dashboard_broadcaster_serializes_compact_binary_payload() -> None:
    payload = DashboardBroadcaster.serialize(_snapshot())
    data = orjson.loads(payload)

    assert data == {
        "v": 7,
        "r": [
            {
                "k": "OpenAI/gpt-4o",
                "p": "OpenAI",
                "m": "gpt-4o",
                "iq_c": 91,
                "iq_o": 90,
                "c": 0,
                "sr": 0.8,
                "l": 125,
                "f": 0,
            }
        ],
    }


def test_state_bus_pushes_outcomes_to_telemetry_ring() -> None:
    route = _route()
    outcome = Outcome(
        request_id="req-1",
        tenant="tenant-a",
        route=route.key,
        workload=WorkloadClass.CHAT,
        succeeded=True,
        error_class=None,
        latency_s=0.1,
        prompt_tokens=1,
        completion_tokens=2,
        cost_usd=0.0,
        at=1.0,
    )
    bus = StateBus(
        registry=SimpleNamespace(version=lambda: 0, iter_routes=lambda: (route,)),
        circuits=SimpleNamespace(snapshot=lambda: {}),
        tenants=SimpleNamespace(record_usage=lambda *_args: None),
        projector=SimpleNamespace(
            apply=lambda _outcome: None,
            get=lambda _key, _circuit: None,
        ),
    )

    bus.emit(outcome)

    assert bus.state_version == 1
    assert bus.telemetry_ring.snapshot() == [outcome]


def test_state_bus_dashboard_routes_avoid_snapshot_rebuild() -> None:
    route = _route()
    state = _state()
    bus = StateBus(
        registry=SimpleNamespace(version=lambda: 0, iter_routes=lambda: (route,)),
        circuits=SimpleNamespace(snapshot=lambda: {}),
        tenants=SimpleNamespace(record_usage=lambda *_args: None),
        projector=SimpleNamespace(
            apply=lambda _outcome: None,
            get=lambda _key, _circuit: state,
        ),
    )

    routes = list(bus.dashboard_routes())

    default_circuit = CircuitStatus(
        state=CircuitState.CLOSED,
        open_until=None,
        reason=None,
        consecutive_opens=0,
        last_close_attempt=None,
    )
    assert routes == [(route, state, default_circuit)]


def test_dashboard_broadcaster_drops_oldest_frame_for_slow_client() -> None:
    broadcaster = DashboardBroadcaster(SimpleNamespace(snapshot=lambda: _snapshot()))
    queue = broadcaster.register()

    # Fill the queue to its maxsize (10) then push one more to trigger eviction.
    for i in range(10):
        broadcaster.broadcast(f"frame-{i}".encode())
    assert queue.qsize() == 10

    # This 11th broadcast should evict the oldest (frame-0) and insert frame-10.
    broadcaster.broadcast(b"frame-10")
    assert queue.qsize() == 10
    assert queue.get_nowait() == b"frame-1"  # frame-0 was dropped


def test_dashboard_broadcaster_tracks_registered_clients() -> None:
    broadcaster = DashboardBroadcaster(SimpleNamespace(snapshot=lambda: _snapshot()))
    queue = broadcaster.register()

    assert broadcaster.client_count == 1

    broadcaster.unregister(queue)
    assert broadcaster.client_count == 0


async def test_dashboard_websocket_sends_binary_frames() -> None:
    dashboard_ws.set_admin_token("secret-token-for-tests")

    class _FakeBroadcaster:
        def __init__(self) -> None:
            self.queue: asyncio.Queue[bytes] = asyncio.Queue()
            self.unregistered = False

        def register(self) -> asyncio.Queue[bytes]:
            return self.queue

        def unregister(self, queue: asyncio.Queue[bytes]) -> None:
            self.unregistered = True

    class _FakeWebSocket:
        def __init__(self, broadcaster: _FakeBroadcaster) -> None:
            self.headers = {"sec-websocket-protocol": "conduit-auth-secret-token-for-tests"}
            self.app = SimpleNamespace(
                state=SimpleNamespace(dashboard_broadcaster=broadcaster),
            )
            self.sent: list[bytes] = []

        async def accept(self, subprotocol: str) -> None:
            assert subprotocol == "conduit-auth-secret-token-for-tests"

        async def close(self, *, code: int, reason: str) -> None:
            raise AssertionError("unexpected close")

        async def send_bytes(self, payload: bytes) -> None:
            self.sent.append(payload)

    broadcaster = _FakeBroadcaster()
    websocket = _FakeWebSocket(broadcaster)
    broadcaster.queue.put_nowait(b"binary-payload")

    task = asyncio.create_task(state_stream(websocket))
    for _ in range(10):
        if websocket.sent:
            break
        await asyncio.sleep(0)

    assert websocket.sent == [b"binary-payload"]
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task

    assert broadcaster.unregistered


def test_dashboard_broadcaster_sends_initial_payload_on_registration() -> None:
    broadcaster = DashboardBroadcaster(SimpleNamespace(snapshot=lambda: _snapshot()))
    broadcaster._last_payload = b"initial-state"

    queue = broadcaster.register()

    assert queue.qsize() == 1
    assert queue.get_nowait() == b"initial-state"
