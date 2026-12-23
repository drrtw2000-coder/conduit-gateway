from __future__ import annotations

import asyncio
from types import SimpleNamespace

from prometheus_client import generate_latest

from kernel.clock import now_mono
from kernel.identity import RequestId, RouteKey, TenantId
from kernel.types import Outcome, WorkloadClass
from telemetry.metrics import MetricsRegistry, MetricsSink, metrics_endpoint


def test_metrics_sink_updates_prometheus_from_outcome() -> None:
    registry = MetricsRegistry()
    sink = MetricsSink(registry)
    outcome = Outcome(
        request_id=RequestId("01J0TEST000000000000000001"),
        tenant=TenantId("tenant-a"),
        route=RouteKey("OpenAI/gpt-4o"),
        workload=WorkloadClass.CHAT,
        succeeded=True,
        error_class=None,
        latency_s=0.25,
        prompt_tokens=7,
        completion_tokens=3,
        cost_usd=0.0,
        at=now_mono(),
    )

    sink._process_outcome(outcome)

    rendered = generate_latest(registry).decode()
    # adapter_calls carries {provider, status} only — no model label (by design
    # for low cardinality; adding model would create provider×model×status blowup).
    expected_call = 'conduit_adapter_calls_total{provider="OpenAI",status="success"} 1.0'
    expected_prompt = 'conduit_tokens_total{direction="prompt",provider="OpenAI"} 7.0'
    # Also verify adapter_calls has exactly the intended label set.
    labels = registry.adapter_calls._labelnames
    assert set(labels) == {"provider", "status"}, (
        f"Expected {{provider, status}}, got {set(labels)}"
    )
    assert expected_call in rendered
    assert expected_prompt in rendered


def test_metrics_endpoint_uses_app_registry() -> None:
    registry = MetricsRegistry()
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(metrics_registry=registry)))
    response = asyncio.run(metrics_endpoint(request))  # type: ignore[arg-type]

    assert response.media_type.startswith("text/plain")
    assert b"conduit_http_requests_total" in response.body
