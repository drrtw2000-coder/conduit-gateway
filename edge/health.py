"""
Deep health probes for upstream provider connectivity.

These are NOT called on the serving path. They are for monitoring
systems, dashboards, and operator debugging.

Phase 1 change: _PROBE_URLS eliminated. All probe URLs now come from
effects.provider_registry.PROVIDER_ENDPOINTS — the single source of truth.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx
from fastapi import APIRouter, Request

from effects.provider_registry import get_endpoint
from kernel.identity import ProviderName
from state.wire import StateLayer

__all__ = ["router"]

log = logging.getLogger(__name__)
router = APIRouter()

_PROBE_TIMEOUT_S: float = 10.0


@router.get("/health/deep")
async def deep_health(request: Request) -> dict[str, Any]:
    """
    Probe each provider's API endpoint and report connectivity.
    This is a monitoring endpoint, not a serving-path endpoint.
    It may take up to _PROBE_TIMEOUT_S seconds to complete.
    """
    state: StateLayer = request.app.state.state_layer
    snap = state.bus.snapshot()

    # Collect unique providers from active routes
    providers = sorted({str(rs.route.provider) for rs in snap.routes})

    # Probe each provider concurrently
    tasks = {
        provider: asyncio.create_task(
            _probe_provider(provider),
            name=f"health-probe-{provider}",
        )
        for provider in providers
    }

    results: dict[str, Any] = {}
    for provider, task in tasks.items():
        try:
            reachable = await asyncio.wait_for(task, timeout=_PROBE_TIMEOUT_S)
            results[provider] = {
                "reachable": reachable,
                "error": None,
            }
        except asyncio.TimeoutError:
            results[provider] = {
                "reachable": False,
                "error": "timeout",
            }
        except Exception as exc:
            results[provider] = {
                "reachable": False,
                "error": str(exc)[:200],
            }

    healthy_count = sum(1 for r in results.values() if r["reachable"])
    total_count = len(results)

    return {
        "status": "ok" if healthy_count > 0 else "degraded",
        "version": "2.0.0",
        "routes": len(snap.routes),
        "state_version": snap.state_version,
        "providers_healthy": healthy_count,
        "providers_total": total_count,
        "providers": results,
    }


async def _probe_provider(provider: str) -> bool:
    """Probe a provider's health endpoint. Returns True if reachable."""
    # ── 1.1: Single registry lookup replaces _PROBE_URLS dict ──────────
    endpoint = get_endpoint(ProviderName(provider))
    if endpoint is None or endpoint.probe_url is None:
        return True  # No probe URL → assume reachable

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(endpoint.probe_url)
            return resp.status_code < 500
    except httpx.ConnectError:
        return False
    except httpx.TimeoutException:
        return False
    except Exception:
        return False
