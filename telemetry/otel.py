from __future__ import annotations

import logging
from typing import cast

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SpanExporter
from opentelemetry.semconv.resource import ResourceAttributes
from opentelemetry.trace import Status, StatusCode
from starlette.types import ASGIApp, Receive, Scope, Send

from telemetry.context import get_context

__all__ = ["OTelMiddleware", "init_otel"]

log = logging.getLogger(__name__)

_provider: list[TracerProvider | None] = [None]


def init_otel(service_name: str = "conduit-v2", endpoint: str | None = None) -> trace.Tracer:
    if _provider[0] is None:
        current = trace.get_tracer_provider()
        if isinstance(current, TracerProvider):
            _provider[0] = current
        else:
            resource = Resource.create({ResourceAttributes.SERVICE_NAME: service_name})
            provider = TracerProvider(resource=resource)
            exporter = _exporter(endpoint)
            provider.add_span_processor(
                BatchSpanProcessor(exporter, max_queue_size=2048, max_export_batch_size=512)
            )
            trace.set_tracer_provider(provider)
            _provider[0] = provider

    provider = cast(TracerProvider, _provider[0])
    return provider.get_tracer(__name__)


class OTelMiddleware:
    """Raw ASGI middleware that creates one root span per HTTP request."""

    def __init__(self, app: ASGIApp, tracer: trace.Tracer) -> None:
        self.app = app
        self.tracer = tracer

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        span_name = f"HTTP {scope.get('method', 'GET')}"
        status_code = 500

        async def send_wrapper(message: dict[str, object]) -> None:
            nonlocal status_code
            if message.get("type") == "http.response.start":
                raw_status = message.get("status")
                if isinstance(raw_status, int):
                    status_code = raw_status
            await send(message)

        with self.tracer.start_as_current_span(span_name) as span:
            ctx = get_context()
            if ctx is not None:
                span.set_attribute("conduit.request_id", str(ctx.request_id))
                span.set_attribute("conduit.tenant", str(ctx.tenant))
                if ctx.workload is not None:
                    span.set_attribute("conduit.workload", ctx.workload.value)
                if ctx.route is not None:
                    span.set_attribute("conduit.route", str(ctx.route))

            try:
                await self.app(scope, receive, cast(Send, send_wrapper))
            except Exception as exc:
                log.debug("otel middleware: downstream raised", exc_info=True)
                span.set_status(Status(StatusCode.ERROR, str(exc)))
                span.record_exception(exc)
                raise

            span.set_attribute("http.response.status_code", status_code)
            if status_code >= 500:
                span.set_status(Status(StatusCode.ERROR, f"HTTP {status_code}"))
            else:
                span.set_status(Status(StatusCode.OK))


def _exporter(endpoint: str | None) -> SpanExporter:
    if endpoint:
        return OTLPSpanExporter(endpoint=endpoint)
    return ConsoleSpanExporter()
