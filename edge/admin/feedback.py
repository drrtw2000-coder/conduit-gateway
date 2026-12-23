"""
Cognitive Cockpit admin endpoints.

``/admin/feedback/stream``
    SSE stream of real-time Bayesian routing mutations.  Late joiners
    receive a replay of recent history before live events.

``/admin/feedback/cognitive_state``
    Snapshot of the epistemic state of every route: success probability,
    confidence, latency, IQ, and circuit state.

Secured under ``/admin`` — reuses existing admin token authentication
and bypasses tenant admission checks.
"""

from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from kernel.clock import now_mono
from state.wire import StateLayer
from telemetry.feedback import FeedbackObserver

__all__ = ["router"]

router = APIRouter(prefix="/feedback", tags=["Cognitive Cockpit"])


@router.get("/stream")
async def feedback_stream(request: Request) -> StreamingResponse:
    """
    Server-Sent Events (SSE) stream of real-time routing mutations.
    Powers the Cognitive Cockpit UI.
    """
    observer: FeedbackObserver | None = getattr(request.app.state, "feedback_observer", None)
    if not observer:
        return StreamingResponse(
            iter(['data: {"error": "observer not initialized"}\n\n']),
            media_type="text/event-stream",
        )

    async def event_generator():
        try:
            async for event in observer.subscribe():
                payload = {
                    "ts": event.ts,
                    "loop": event.loop_type,
                    "route": str(event.route),
                    "type": event.event_type,
                    "data": event.payload,
                }
                yield f"data: {json.dumps(payload)}\n\n"
        except asyncio.CancelledError:
            pass  # Client disconnected

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/cognitive_state")
async def cognitive_state(request: Request) -> JSONResponse:
    """
    Snapshot of the current epistemic state of the router.

    Evidence is computed as ``alpha + beta - 2.0`` to account for the
    Phase 3 decay floor (``BetaPosterior.decayed`` floors at 1.0/1.0).
    Confidence saturates at 50 accumulated outcomes for UI scaling.
    """
    state: StateLayer = request.app.state.state_layer
    routes = []

    for route, state_snap, circuit in state.bus.dashboard_routes():
        p = state_snap.effective_posterior(now_mono())

        # Evidence beyond the decay floor baseline (alpha=1 + beta=1 = 2.0)
        evidence = max(0.0, (p.alpha + p.beta) - 2.0)
        confidence = min(1.0, evidence / 50.0)

        routes.append(
            {
                "route": str(route.key),
                "provider": str(route.provider),
                "model": str(route.model),
                "success_prob": p.mean,
                "confidence": round(confidence, 4),
                "latency_ewma_ms": int(state_snap.latency_ewma_s * 1000),
                "iq": state_snap.iq_observed,
                "iq_variance": state_snap.iq_variance,
                "circuit": circuit.state.value,
                "consecutive_failures": state_snap.consecutive_failures,
            }
        )

    return JSONResponse({"routes": routes})
