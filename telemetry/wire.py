from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Protocol

from fastapi import FastAPI
from starlette.routing import Route

from kernel.identity import ProviderName, RouteKey
from ops.background import TaskSpawner
from ops.settings import Settings
from state.protocols import StateBus
from telemetry.audit import AuditLog
from telemetry.logging import configure_structured_logging
from telemetry.metrics import MetricsRegistry, MetricsSink, metrics_endpoint
from telemetry.otel import OTelMiddleware, init_otel
from telemetry.replay import ReplaySink

__all__ = ["TelemetryComponents", "wire_telemetry"]

log = logging.getLogger(__name__)


@dataclass(slots=True)
class TelemetryComponents:
    audit_log: AuditLog | None
    metrics_registry: MetricsRegistry | None
    metrics_sink: MetricsSink | None
    replay_sink: ReplaySink


class _HasStateBus(Protocol):
    bus: StateBus


def wire_telemetry(
    app: FastAPI,
    bus: StateBus,
    settings: Settings,
    *,
    background: TaskSpawner | None = None,
) -> TelemetryComponents:
    if settings.telemetry.structured_logs:
        configure_structured_logging()

    metrics_registry: MetricsRegistry | None = None
    metrics_sink: MetricsSink | None = None
    if settings.telemetry.prometheus_enabled:
        metrics_registry = MetricsRegistry()
        app.state.metrics_registry = metrics_registry
        metrics_sink = MetricsSink(
            metrics_registry,
            budget_availability=lambda provider: _budget_availability(app, provider),
            circuit_state=lambda route: _circuit_state(app, route),
        )
        _spawn(background, metrics_sink.consume(bus), "metrics-sink")
        _add_metrics_route(app)

    if settings.telemetry.otel_enabled:
        tracer = init_otel(
            service_name="conduit-v2",
            endpoint=settings.telemetry.otel_endpoint or None,
        )
        app.add_middleware(OTelMiddleware, tracer=tracer)

    audit_log = None
    if settings.telemetry.audit_log:
        audit_log = AuditLog(settings.storage.data_dir / "audit.jsonl")
        app.state.audit_log = audit_log

    replay_sink = ReplaySink(
        capacity=settings.telemetry.replay_capacity,
        flush_path=settings.telemetry.replay_flush_path,
        flush_interval_s=settings.telemetry.replay_flush_interval_s,
    )
    app.state.replay_sink = replay_sink
    _spawn(background, replay_sink.run(), "replay-flush")

    log.info("Telemetry stack wired")
    return TelemetryComponents(
        audit_log=audit_log,
        metrics_registry=metrics_registry,
        metrics_sink=metrics_sink,
        replay_sink=replay_sink,
    )


def _spawn(background: TaskSpawner | None, coro: Awaitable[object], name: str) -> None:
    if background is not None:
        background.submit(coro, name=name)
        return

    async def _run(coro: Awaitable[object]) -> None:
        await coro

    task: asyncio.Task[None] = asyncio.create_task(_run(coro), name=name)
    if task.done():
        task.exception()


def _add_metrics_route(app: FastAPI) -> None:
    if any(getattr(route, "path", None) == "/metrics" for route in app.router.routes):
        return
    app.router.routes.append(Route("/metrics", metrics_endpoint, methods=["GET"]))


def _budget_availability(app: FastAPI, provider: str) -> float:
    state = getattr(app.state, "state_layer", None)
    if state is None:
        return 0.0
    return float(state.budgets.availability(ProviderName(provider)))


def _circuit_state(app: FastAPI, route: str) -> int:
    state = getattr(app.state, "state_layer", None)
    if state is None:
        return 0
    try:
        status = state.circuits.status(RouteKey(route))
    except ValueError:
        return 0
    return 1 if status.state.value == "open" else 0
