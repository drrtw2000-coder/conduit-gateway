from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import random
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, cast

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

from brain.router import Brain
from edge.admin.router import router as admin_router
from edge.admin.router import ws_router as admin_ws_router
from edge.dashboard.websocket import router as dashboard_router
from edge.dashboard.websocket import set_admin_token
from edge.frontends.anthropic import router as anthropic_router
from edge.frontends.ollama import router as ollama_router
from edge.frontends.openai import OpenAIWireError
from edge.frontends.openai import router as openai_router
from edge.health import router as health_router
from edge.middleware.admission import AdmissionMiddleware, load_tenant_keys
from edge.middleware.blast_door import BlastDoorMiddleware
from edge.middleware.errors import (
    classified_error_handler,
    gateway_error_handler,
    openai_wire_error_handler,
    request_validation_error_handler,
)
from effects.discovery import DiscoveryResult
from effects.learning.capability_prober import CapabilityProber
from effects.learning.capability_restore import CapabilityRestorer
from effects.learning.eval_loop import EvalLoop
from effects.learning.judge import Judge
from effects.learning.shadow import ShadowMirror
from kernel.errors import ClassifiedError, GatewayError
from ops.background import BackgroundLoop
from ops.http_client import LoopScopedHTTPClient
from ops.settings import Settings
from orchestration.wire import build_orchestration
from state.protocols import RegistryDelta
from state.wire import StateLayer, build_state_layer
from telemetry.context_middleware import ContextPropagationMiddleware
from telemetry.dashboard import DashboardBroadcaster
from telemetry.wire import TelemetryComponents, wire_telemetry

log = logging.getLogger(__name__)


# Model discovery cadence and jitter (T4-D: prevent thundering herd across
# horizontally-scaled gateway instances).
_DISCOVERY_INTERVAL_S: float = 3600.0
_DISCOVERY_JITTER_S: float = 300.0  # ±5 minutes


# ---------------------------------------------------------------------------
# Middleware ordering invariant (verified against Starlette internals)
# ---------------------------------------------------------------------------
# Starlette's `add_middleware` does `self.user_middleware.insert(0, ...)`.
# `build_middleware_stack` iterates `reversed(self.user_middleware)`, wrapping
# the router with each in turn. The LAST `insert(0)` call ends up at index 0,
# which is the LAST iteration of `reversed()`, which is the OUTERMOST wrapper.
#
# The invariant that matters: CORSMiddleware must be OUTER to
# AdmissionMiddleware so OPTIONS preflight short-circuits before Admission
# can return 401. Other middleware (e.g. RequestIDASGIMiddleware) may sit
# outside CORS harmlessly — they pass OPTIONS through without short-circuiting.
#
# Final user_middleware (outer -> inner):
#   [0] RequestIDASGIMiddleware        (added LAST)
#   [1] CORSMiddleware
#   [2] AdmissionMiddleware
#   [3] BlastDoorMiddleware
#   [4] ContextPropagationMiddleware   (added FIRST)
# Verified at startup by `_verify_middleware_order`.
# ---------------------------------------------------------------------------


class RequestIDASGIMiddleware:
    """Pure ASGI middleware that injects X-Request-ID into responses.

    Replaces the BaseHTTPMiddleware-based @app.middleware("http")
    pattern that buffered SSE streams.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_wrapper(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                req_id = scope.get("state", {}).get("request_id", "unknown")
                headers.append((b"x-request-id", str(req_id).encode("utf-8")))
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_wrapper)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings

    # 500 concurrent connections PER HOST to prevent global pool starvation.
    # Use a loop-scoped client: each event loop (serving loop + BackgroundLoop's
    # dedicated thread loop) gets its own httpx.AsyncClient, since httpx
    # primitives bind to the first loop that drives them. Sharing a single
    # client across loops raised "bound to a different event loop".
    per_host_limits = httpx.Limits(
        max_connections=500,
        max_keepalive_connections=100,
        keepalive_expiry=30.0,
    )

    http = LoopScopedHTTPClient(
        timeout=httpx.Timeout(60.0, connect=10.0),
        limits=per_host_limits,
    )

    state = await build_state_layer(settings, http)
    app.state.state_layer = state
    app.state.feedback_observer = state.observer

    # Load tenant API keys from tenants.yaml into the admission middleware so
    # authenticated requests resolve to their tenant instead of DEFAULT_TENANT.
    load_tenant_keys(state.tenants.tenant_keys())

    brain = Brain.from_settings(settings.routing, settings.workloads)
    app.state.brain = brain

    background = BackgroundLoop()
    await background.start()
    app.state.background = background
    app.state.cpu_executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=settings.http.cpu_pool_workers  # P8/P2: was hardcoded 128
    )

    # ── 3.1: Two-phase boot — submit discovery to background ────────
    async def _boot_discovery() -> None:
        try:
            log.info("Boot discovery: starting background model sync...")
            delta = await state.registry.refresh(state.discovery)

            # ── 4.1: Structured boot summary ──────────────────────────
            disc_result = state.discovery.last_result
            if disc_result is not None:
                log.info("Boot %s", disc_result.summary_line())
                for pr in disc_result.providers:
                    if pr.status == "ok":
                        log.info(
                            "  Live:     %s (%d models, %.1fs)",
                            pr.provider,
                            pr.model_count,
                            pr.duration_s,
                        )
                    elif pr.status in ("failed", "cached"):
                        log.info(
                            "  Fallback: %s (%s%s)",
                            pr.provider,
                            pr.status,
                            f" — {pr.error}" if pr.error else "",
                        )

            # ── 4.2: Record discovery metrics ─────────────────────────
            _record_discovery_metrics(app, disc_result)

            # ── 4.3: Emit discovery events to EventStream ─────────────
            _emit_discovery_events(state, delta)

            if delta.added or delta.removed or delta.modified:
                log.info(
                    "Boot discovery: +%d / -%d / *%d routes",
                    len(delta.added),
                    len(delta.removed),
                    len(delta.modified),
                )
                if delta.removed:
                    state.prune_removed_routes(delta.removed)
                if delta.added:
                    state.seed_new_routes(delta.added)  # ── 6.1: Lineage seeding
            else:
                log.info("Boot discovery: no changes from static config.")
        except Exception as e:
            log.exception("Boot discovery failed: %s", e)

    background.submit(_boot_discovery(), name="boot-discovery")

    dashboard_broadcaster = DashboardBroadcaster(
        state.bus,
        budgets=state.budgets,  # Inject budgets for deep observability (concurrency, headroom, key health)
        tick_hz=settings.telemetry.dashboard_tick_hz,
    )
    app.state.dashboard_broadcaster = dashboard_broadcaster
    background.submit(dashboard_broadcaster.run(), name="dashboard-broadcaster")

    async def _model_sync_loop() -> None:
        initial_delay = random.uniform(0, _DISCOVERY_JITTER_S)
        await asyncio.sleep(initial_delay)
        while True:
            jitter = random.uniform(-_DISCOVERY_JITTER_S, _DISCOVERY_JITTER_S)
            interval = max(60.0, _DISCOVERY_INTERVAL_S + jitter)
            await asyncio.sleep(interval)
            try:
                # ── 5.2: Check adaptive schedule ──────────────────────
                # If discovery has adaptive scheduling, check if any
                # provider is actually due for refresh
                if hasattr(state.discovery, "get_next_refresh"):
                    now_ts = time.time()
                    due_providers = [
                        prov
                        for prov in state.discovery._providers.providers
                        if state.discovery.get_next_refresh(prov) <= now_ts
                    ]
                    if not due_providers:
                        log.debug("No providers due for refresh; skipping cycle")
                        continue

                delta = await state.registry.refresh(state.discovery)

                # ── 5.2: Record outcomes for adaptive scheduling ──────
                if hasattr(state.discovery, "record_refresh_outcome"):
                    disc_result = state.discovery.last_result
                    if disc_result:
                        for pr in disc_result.providers:
                            if pr.status == "ok":
                                state.discovery.record_refresh_outcome(
                                    pr.provider,
                                    pr.model_count,  # approximate
                                    pr.model_count,
                                )

                # ── 4.1: Periodic discovery summary ───────────────────
                disc_result = state.discovery.last_result
                if disc_result is not None:
                    log.info("Sync %s", disc_result.summary_line())

                # ── 4.2: Record discovery metrics ─────────────────────
                _record_discovery_metrics(app, disc_result)

                # ── 4.3: Emit discovery events ────────────────────────
                _emit_discovery_events(state, delta)

                if delta.added or delta.removed or delta.modified:
                    log.info(
                        "Model Sync: +%d / -%d / *%d routes",
                        len(delta.added),
                        len(delta.removed),
                        len(delta.modified),
                    )
                    if delta.removed:
                        state.prune_removed_routes(delta.removed)
                    if delta.added:
                        state.seed_new_routes(delta.added)  # ── 6.1: Lineage seeding
            except Exception as e:
                log.exception("Model sync loop failed: %s", e)

    background.submit(_model_sync_loop(), name="model-discovery-sync")

    telemetry = wire_telemetry(app, state.bus, settings, background=background)
    app.state.telemetry = telemetry

    if state.overrides is None:
        raise RuntimeError("OverrideStore is required")
    overrides = state.overrides
    app.state.overrides = overrides

    lifecycle = build_orchestration(
        state=state,
        brain=brain,
        settings=settings,
        http=http,
        background=background,
        shadow=None,
        replay_sink=telemetry.replay_sink,
        cpu_executor=app.state.cpu_executor,
    )
    app.state.lifecycle = lifecycle

    # ── 6.3: Autonomous Capability Tasting ──────────────────────────
    # Requires the Lifecycle (serves real probes) and overrides (grants caps).
    capability_prober = CapabilityProber(
        lifecycle=lifecycle,
        state=state,
        overrides=overrides,
        background=background,
    )
    app.state.capability_prober = capability_prober
    await capability_prober.start()

    judge = Judge(
        lifecycle=lifecycle,
        judge_route_hint=settings.learning.judge_route_hint,
        background=background,
    )
    app.state.judge = judge

    shadow = None
    if settings.learning.enabled:
        shadow = ShadowMirror(
            lifecycle=lifecycle,
            state=state,
            judge=judge,
            background=background,
            mirror_ratio=settings.learning.shadow_traffic_ratio,
        )
        app.state.shadow = shadow
        lifecycle.attach_shadow(shadow)

    log.info("Conduit v2 Ready. Edge mounted.")
    log.info("Dashboard: http://127.0.0.1:1338/dashboard")

    eval_loop = None
    restorer = None

    if settings.learning.enabled:
        eval_loop = EvalLoop(
            lifecycle=lifecycle,
            state=state,
            judge=judge,
            background=background,
            settings=settings.learning,
        )
        app.state.eval_loop = eval_loop
        await eval_loop.start()

        if settings.learning.cap_restore_enabled:
            restorer = CapabilityRestorer(
                lifecycle=lifecycle,
                state=state,
                overrides=overrides,
                background=background,
                base_backoff_s=settings.learning.cap_restore_base_backoff_s,
                max_backoff_s=settings.learning.cap_restore_max_backoff_s,
                jitter_ratio=settings.learning.cap_restore_jitter_ratio,
            )
            app.state.restorer = restorer
            await restorer.start()
            log.info("Capability restorer started (cap_restore_enabled=true)")
        else:
            log.info("Capability restorer disabled (cap_restore_enabled=false)")

        log.info("Learning loops started (enabled=true)")
    else:
        log.info("Learning loops disabled (enable via learning.enabled)")

    try:
        yield
    finally:
        log.info("Shutting down Conduit...")
        if eval_loop is not None:
            await eval_loop.stop()
        if restorer is not None:
            await restorer.stop()
        if isinstance(telemetry, TelemetryComponents):
            telemetry.replay_sink.flush()
        await background.stop()
        await state.close()

        # http.aclose() closes all per-loop clients (LoopScopedHTTPClient).
        await http.aclose()
        app.state.cpu_executor.shutdown(wait=True)

        # Gracefully stop the logging queue listener to flush remaining logs
        listener = getattr(logging.getLogger(), "_queue_listener", None)
        if listener is not None:
            listener.stop()


# ---------------------------------------------------------------------------
# CORS resolution
# ---------------------------------------------------------------------------
def _resolve_cors_origins(settings: Settings) -> tuple[str, ...]:
    """Resolve the CORS origin allowlist.

    Priority:
      1. ``CONDUIT__HTTP__CORS_ORIGINS`` (comma-separated explicit origins)
      2. ``CONDUIT__HTTP__CORS_ALLOW_ALL=true`` enables wildcard (insecure)
      3. Fallback: empty tuple (no cross-origin; same-origin works fine)

    Bearer-token APIs do not need ``allow_credentials=True`` -- that flag
    is only relevant for cookies, HTTP auth, and client certificates.
    """
    explicit = str(getattr(settings.http, "cors_origins", "") or "")
    if explicit.strip():
        origins = tuple(o.strip() for o in explicit.split(",") if o.strip())
        if origins:
            return origins

    if bool(getattr(settings.http, "cors_allow_all", False)):
        return ("*",)

    return ()


def _build_cors_kwargs(settings: Settings) -> dict[str, Any]:
    """Build CORSMiddleware constructor kwargs from settings."""
    origins = _resolve_cors_origins(settings)
    allow_credentials = bool(getattr(settings.http, "cors_allow_credentials", False))
    max_age = int(getattr(settings.http, "cors_max_age_s", 600))

    # Fetch spec: wildcard + credentials is invalid; browsers reject it.
    if "*" in origins and allow_credentials:
        log.warning(
            "CORS: allow_credentials=True is incompatible with wildcard "
            "origins per Fetch spec; disabling credentials."
        )
        allow_credentials = False

    return dict(
        allow_origins=list(origins),
        allow_credentials=allow_credentials,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-Session-Id",
            "X-Conduit-Provider",
            "X-Conduit-Timeout",
            "X-Request-ID",
            "traceparent",
            "tracestate",
        ],
        expose_headers=["X-Request-ID", "X-Accel-Buffering"],
        max_age=max_age,
    )


# ---------------------------------------------------------------------------
# Middleware-ordering invariant guard (verified against Starlette internals)
# ---------------------------------------------------------------------------
def _verify_middleware_order(app: FastAPI) -> None:
    """Assert CORSMiddleware sits OUTER to AdmissionMiddleware so that an OPTIONS
    preflight is answered by CORS before Admission can return 401. Outer == lower
    index in user_middleware (Starlette inserts at 0; reversed() wraps, so index 0
    is the outermost shell). Other middleware (e.g. RequestID) may sit outside CORS
    harmlessly — they pass OPTIONS through without short-circuiting."""
    stack = getattr(app, "user_middleware", [])
    classes = [m.cls for m in stack]
    if CORSMiddleware not in classes:
        raise RuntimeError("CORSMiddleware must be registered.")
    if AdmissionMiddleware not in classes:
        raise RuntimeError("AdmissionMiddleware must be registered.")
    cors_i = classes.index(CORSMiddleware)
    adm_i = classes.index(AdmissionMiddleware)
    if cors_i >= adm_i:  # CORS must be strictly outer (lower index) than Admission
        chain = " -> ".join(c.__name__ for c in classes)
        raise RuntimeError(
            "Middleware ordering invariant violated: CORSMiddleware must be OUTER to "
            "AdmissionMiddleware (lower user_middleware index) so OPTIONS preflight "
            f"short-circuits before auth. Got CORS@{cors_i}, Admission@{adm_i}. "
            f"user_middleware (outer -> inner): {chain}."
        )


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def _record_discovery_metrics(app: FastAPI, disc_result: DiscoveryResult | None) -> None:
    """Record Prometheus metrics from a DiscoveryResult."""
    if disc_result is None:
        return
    registry = getattr(app.state, "metrics_registry", None)
    if registry is None:
        return
    for pr in disc_result.providers:
        registry.discovery_total.labels(
            provider=str(pr.provider),
            status=pr.status,
        ).inc()
        if pr.status == "ok":
            registry.discovery_models_found.labels(
                provider=str(pr.provider),
            ).set(pr.model_count)
        registry.discovery_duration.labels(
            provider=str(pr.provider),
        ).observe(pr.duration_s)


def _emit_discovery_events(state: StateLayer, delta: RegistryDelta) -> None:
    """Emit discovery add/remove events to the EventStream."""
    import orjson

    from state.persistence.event_stream import Event

    now_ts = time.time()
    for route in delta.added:
        state.events.append(
            Event(
                ts=now_ts,
                kind="discovery_add",
                route=route.key,
                tenant=None,
                payload=orjson.dumps(
                    {
                        "provider": str(route.provider),
                        "model": str(route.model),
                    }
                ),
            )
        )
    for key in delta.removed:
        state.events.append(
            Event(
                ts=now_ts,
                kind="discovery_remove",
                route=key,
                tenant=None,
                payload=orjson.dumps({"route": str(key)}),
            )
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.load()

    # No middleware=[] in constructor. RequestIDASGIMiddleware is added last
    # so insert(0) puts it at index 0 of user_middleware, making it the
    # outermost wrapper.  CORS is added before RequestID but still outer to
    # AdmissionMiddleware, which is the invariant that matters for OPTIONS
    # preflight short-circuits.
    app = FastAPI(title="Conduit v2", lifespan=lifespan)
    app.state.settings = settings

    # Inner layers first. After all add_middleware calls complete, the
    # user_middleware list (outermost -> innermost) will be:
    #   [0] RequestIDASGIMiddleware        (added LAST)
    #   [1] CORSMiddleware
    #   [2] AdmissionMiddleware
    #   [3] BlastDoorMiddleware
    #   [4] ContextPropagationMiddleware   (added FIRST here)
    app.add_middleware(ContextPropagationMiddleware)
    app.add_middleware(
        BlastDoorMiddleware,
        max_body_bytes=settings.http.max_body_bytes,
        default_timeout_s=settings.http.request_timeout_s,
    )
    app.add_middleware(AdmissionMiddleware)

    # CORS — must be AFTER Admission for preflight to bypass auth. Verified
    # below after the final add_middleware call.
    app.add_middleware(CORSMiddleware, **_build_cors_kwargs(settings))

    app.add_exception_handler(GatewayError, cast(Any, gateway_error_handler))
    app.add_exception_handler(ClassifiedError, cast(Any, classified_error_handler))
    app.add_exception_handler(OpenAIWireError, cast(Any, openai_wire_error_handler))
    app.add_exception_handler(RequestValidationError, cast(Any, request_validation_error_handler))

    app.add_middleware(RequestIDASGIMiddleware)

    # Enforce the invariant after the final add_middleware call so the
    # full stack (RequestID -> CORS -> Admission -> BlastDoor -> Context)
    # is visible.  See the module-level comment for the exact order.
    _verify_middleware_order(app)

    app.include_router(openai_router)
    app.include_router(anthropic_router)
    app.include_router(ollama_router)
    app.include_router(dashboard_router)
    app.include_router(health_router)

    admin_token = settings.admin.token
    if admin_token:
        set_admin_token(admin_token)
        # P8/S3: HTTP admin routes carry the require_admin dependency;
        # WS admin routes enforce the same token in-endpoint (fail-closed).
        app.include_router(admin_router)
        app.include_router(admin_ws_router)
    elif not settings.admin.require_token:
        log.warning(
            "Admin router mounted WITHOUT auth (admin.require_token=false, "
            "explicit insecure opt-out). Never expose this beyond localhost."
        )
        app.include_router(admin_router)
        app.include_router(admin_ws_router)
    else:
        log.warning(
            "Admin router disabled (admin token unconfigured; fail-closed). "
            "Set CONDUIT__ADMIN__TOKEN to a strong value to enable /admin."
        )

    @app.get("/health")
    async def health(request: Request) -> dict[str, object]:
        state: StateLayer = request.app.state.state_layer
        snap = state.bus.snapshot()
        return {
            "status": "ok",
            "version": "2.0.0",
            "routes": len(snap.routes),
            "state_version": snap.state_version,
        }

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        """Liveness probe: Returns 200 if the event loop is running."""
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(request: Request) -> JSONResponse:
        state: StateLayer | None = getattr(request.app.state, "state_layer", None)
        if state is None:
            return JSONResponse(
                {"status": "not_ready", "reason": "state_layer_missing"},
                status_code=503,
            )
        routes = state.registry.all()
        if not routes:
            return JSONResponse(
                {"status": "not_ready", "reason": "no_routes_discovered"},
                status_code=503,
            )

        # ── 4.4: Graded readiness with discovery metadata ─────────────────
        disc_result = state.discovery.last_result if state.discovery else None
        if disc_result is not None:
            total_providers = len(disc_result.providers)
            discovery_status = f"{disc_result.live_count}/{total_providers}"
        else:
            discovery_status = "pending"

        return JSONResponse(
            {
                "status": "ready",
                "routes": len(routes),
                "discovery": discovery_status,
                "state_version": state.bus.state_version,
            }
        )

    # Mount static dashboard UI at /dashboard (serves index.html for /)
    _dashboard_dir = Path(__file__).resolve().parent.parent / "dashboard"
    if _dashboard_dir.is_dir():
        app.mount(
            "/dashboard", StaticFiles(directory=str(_dashboard_dir), html=True), name="dashboard-ui"
        )
    else:
        log.warning(
            "Dashboard directory not found at %s; /dashboard will not be served.", _dashboard_dir
        )

    return app


app = create_app()
