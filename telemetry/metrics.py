from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from typing import Protocol

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from starlette.requests import Request
from starlette.responses import Response

from kernel.identity import RouteKey, parse_route_key
from kernel.types import Outcome

__all__ = ["MetricsRegistry", "MetricsSink", "metrics_endpoint"]

log = logging.getLogger(__name__)


class _OutcomeBus(Protocol):
    def subscribe(self) -> AsyncIterator[Outcome]: ...


class MetricsRegistry(CollectorRegistry):
    def __init__(self) -> None:
        super().__init__(auto_describe=True)
        self.http_requests = Counter(
            "conduit_http_requests_total",
            "Total HTTP requests",
            ["tenant", "workload", "status"],
            registry=self,
        )
        self.routing_decisions = Counter(
            "conduit_routing_decisions_total",
            "Brain routing decisions",
            ["workload", "status"],
            registry=self,
        )
        self.adapter_calls = Counter(
            "conduit_adapter_calls_total",
            "Upstream adapter calls",
            ["provider", "status"],
            registry=self,
        )
        self.adapter_latency = Histogram(
            "conduit_adapter_duration_seconds",
            "Upstream adapter latency",
            ["provider"],
            buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0),
            registry=self,
        )
        self.tokens_total = Counter(
            "conduit_tokens_total",
            "Tokens processed",
            ["provider", "direction"],
            registry=self,
        )
        self.budget_availability = Gauge(
            "conduit_budget_availability",
            "Provider budget headroom [0,1]",
            ["provider"],
            registry=self,
        )
        self.circuit_state = Gauge(
            "conduit_circuit_state",
            "Circuit breaker state (0=closed, 1=open)",
            ["route"],
            registry=self,
        )

        # ── 4.2: Discovery metrics ────────────────────────────────────
        self.discovery_total = Counter(
            "conduit_discovery_total",
            "Discovery attempts per provider",
            ["provider", "status"],
            registry=self,
        )
        self.discovery_models_found = Gauge(
            "conduit_discovery_models_found",
            "Models discovered per provider",
            ["provider"],
            registry=self,
        )
        self.discovery_duration = Histogram(
            "conduit_discovery_duration_seconds",
            "Discovery duration per provider",
            ["provider"],
            buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0),
            registry=self,
        )


class MetricsSink:
    """Update Prometheus metrics from StateBus Outcomes only."""

    def __init__(
        self,
        registry: MetricsRegistry,
        *,
        budget_availability: Callable[[str], float] | None = None,
        circuit_state: Callable[[str], int] | None = None,
    ) -> None:
        self._registry = registry
        self._budget_availability = budget_availability
        self._circuit_state = circuit_state
        self._last_circuit: dict[str, int] = {}  # 4.4: change-gate to avoid per-outcome gauge churn

    async def consume(self, bus: _OutcomeBus) -> None:
        async for outcome in bus.subscribe():
            self._process_outcome(outcome)

    def _process_outcome(self, outcome: Outcome) -> None:
        try:
            provider, _model = self._route_parts(outcome.route)
            status = "success" if outcome.succeeded else (outcome.error_class or "unknown")

            self._registry.http_requests.labels(
                tenant=str(outcome.tenant),
                workload=outcome.workload.value,
                status=status,
            ).inc()
            self._registry.routing_decisions.labels(
                workload=outcome.workload.value,
                status=status,
            ).inc()
            self._registry.adapter_calls.labels(
                provider=provider,
                status=status,
            ).inc()
            self._registry.adapter_latency.labels(provider=provider).observe(outcome.latency_s)
            self._registry.tokens_total.labels(
                provider=provider,
                direction="prompt",
            ).inc(outcome.prompt_tokens)
            self._registry.tokens_total.labels(
                provider=provider,
                direction="completion",
            ).inc(outcome.completion_tokens)

            if self._budget_availability is not None:
                self._registry.budget_availability.labels(provider=provider).set(
                    self._budget_availability(provider)
                )
            if self._circuit_state is not None:
                route_str = str(outcome.route)
                cur = self._circuit_state(route_str)
                # 4.4: only update the gauge when the value actually changes —
                # avoids per-outcome writes and lets retired routes age out.
                if self._last_circuit.get(route_str) != cur:
                    self._registry.circuit_state.labels(route=route_str).set(cur)
                    self._last_circuit[route_str] = cur
        except Exception:
            log.debug("metrics: outcome processing failed", exc_info=True)
            log.exception("Failed to process outcome for metrics")

    @staticmethod
    def _route_parts(route_key: object) -> tuple[str, str]:
        try:
            provider, model = parse_route_key(RouteKey(str(route_key)))
            return str(provider), str(model)
        except ValueError:
            return "unknown", str(route_key)


async def metrics_endpoint(request: Request) -> Response:
    registry: MetricsRegistry = request.app.state.metrics_registry
    return Response(content=generate_latest(registry), media_type=CONTENT_TYPE_LATEST)
