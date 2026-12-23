from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from edge.admin.arena import router as arena_router
from edge.admin.auth import require_admin
from edge.admin.feedback import router as feedback_router
from state.wire import StateLayer

# P8/S3: every HTTP route registered on `router` requires a valid admin
# token (Authorization: Bearer or X-Admin-Token, constant-time compare).
# WebSocket routes must NOT ride on this router: FastAPI router-level
# dependencies are Request-typed and do not apply to websocket scopes.
# The arena WS therefore mounts on `ws_router` below and enforces the same
# token check in-endpoint (fail-closed).
router = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)])
ws_router = APIRouter(prefix="/admin")


@router.get("/health")
async def admin_health(request: Request) -> dict[str, object]:
    state: StateLayer = request.app.state.state_layer
    snap = state.bus.snapshot()
    return {
        "status": "ok",
        "routes": len(snap.routes),
        "state_version": snap.state_version,
    }


@router.get("/state")
async def admin_state(request: Request) -> dict[str, object]:
    state: StateLayer = request.app.state.state_layer
    return {
        "budgets": state.budgets.snapshot(),
        "routes": [
            {
                "key": str(rs.route.key),
                "provider": str(rs.route.provider),
                "model": str(rs.route.model),
                "enabled": rs.route.enabled,
                "circuit": rs.state.circuit.state.value,
                "success_rate": round(rs.state.success_posterior.mean, 6),
                "latency_ewma_s": rs.state.latency_ewma_s,
            }
            for rs in state.bus.snapshot().routes
        ],
    }


# ── 5.3: Discovery Admin API ──────────────────────────────────────────


@router.post("/discovery/refresh")
async def discovery_refresh_all(request: Request) -> dict[str, object]:
    """Force an immediate discovery refresh for all providers."""
    state: StateLayer = request.app.state.state_layer
    try:
        delta = await state.registry.refresh(state.discovery)
        disc_result = state.discovery.last_result if state.discovery else None
        return {
            "status": "ok",
            "added": len(delta.added),
            "removed": len(delta.removed),
            "modified": len(delta.modified),
            "summary": disc_result.summary_line() if disc_result else None,
        }
    except Exception as e:
        return {"status": "error", "message": str(e)[:200]}


@router.get("/discovery/status")
async def discovery_status(request: Request) -> dict[str, object]:
    """Get the status of the last discovery cycle."""
    state: StateLayer = request.app.state.state_layer
    disc_result = state.discovery.last_result if state.discovery else None
    if disc_result is None:
        return {"status": "no_discovery_yet", "providers": []}
    return {
        "status": "ok",
        "summary": disc_result.summary_line(),
        "total_models": disc_result.total_models,
        "live_count": disc_result.live_count,
        "fallback_count": disc_result.fallback_count,
        "skipped_count": disc_result.skipped_count,
        "duration_s": disc_result.duration_s,
        "providers": [
            {
                "provider": str(pr.provider),
                "status": pr.status,
                "model_count": pr.model_count,
                "error": pr.error,
                "duration_s": round(pr.duration_s, 2),
            }
            for pr in disc_result.providers
        ],
    }


@router.get("/discovery/cache")
async def discovery_cache(request: Request) -> dict[str, object]:
    """Show the contents of the discovery cache file."""
    state: StateLayer = request.app.state.state_layer
    if not hasattr(state.discovery, "_cache_path") or state.discovery._cache_path is None:
        return {"status": "no_cache_configured"}
    cache_path = state.discovery._cache_path
    if not cache_path.exists():
        return {"status": "cache_empty", "path": str(cache_path)}
    try:
        import json

        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return {
            "status": "ok",
            "path": str(cache_path),
            "version": data.get("version"),
            "discovered_at": data.get("discovered_at"),
            "provider_count": len(data.get("providers", {})),
            "providers": {
                prov: {
                    "model_count": len(info.get("models", [])),
                    "status": info.get("status"),
                }
                for prov, info in data.get("providers", {}).items()
            },
        }
    except Exception as e:
        return {"status": "error", "message": str(e)[:200]}


@router.get("/discovery/metadata")
async def discovery_metadata(request: Request) -> dict[str, object]:
    """Show the metadata extracted from the last discovery cycle."""
    state: StateLayer = request.app.state.state_layer
    if not hasattr(state.discovery, "model_metadata"):
        return {"status": "no_metadata_available"}
    metadata = state.discovery.model_metadata
    if not metadata:
        return {"status": "no_metadata_available", "count": 0}
    return {
        "status": "ok",
        "count": len(metadata),
        "sample": {
            str(key): {
                "context_length": meta.context_length,
                "max_output_tokens": meta.max_output_tokens,
                "input_cost_per_1m": meta.input_cost_per_1m,
                "output_cost_per_1m": meta.output_cost_per_1m,
                "supports_tools": meta.supports_tools,
                "supports_vision": meta.supports_vision,
            }
            for key, meta in list(metadata.items())[:20]
        },
    }


# HTTP sub-routers inherit the auth dependency from `router`.
router.include_router(feedback_router)

# WebSocket sub-routers mount WITHOUT the Request-typed dependency; they
# perform their own constant-time token check (fail-closed) in-endpoint.
ws_router.include_router(arena_router)
