"""
Autonomous Capability Tasting.

Phase 6.2 fix: Added global concurrency limit, per-provider serialization,
capacity-aware scheduling, and inter-probe pacing to prevent the
thundering-herd auth exhaustion cascade.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import TYPE_CHECKING

from kernel.clock import duration, now_mono
from kernel.identity import RequestId, RouteKey, parse_route_key
from kernel.types import (
    CanonicalRequest,
    Capability,
    Content,
    Message,
    ResponseFormatJsonObject,
    ResponseFormatJsonSchema,
    SamplingParams,
    Tool,
    ToolChoiceRequired,
    WorkloadClass,
)

from ._filters import should_probe_capabilities

if TYPE_CHECKING:
    from ops.background import BackgroundLoop
    from orchestration.lifecycle import Lifecycle
    from state.overrides import OverrideStore
    from state.wire import StateLayer

log = logging.getLogger(__name__)

_CAP_PROBE_TENANT = "eval"
_CAP_PROBE_SESSION = "cap-taste"

# ── Concurrency controls ──────────────────────────────────────────────
_GLOBAL_PROBE_LIMIT = 3  # max 3 probes in-flight across ALL providers
_PER_PROVIDER_LIMIT = 1  # max 1 probe per provider at a time
_INTER_PROBE_DELAY_S = 2.0  # seconds between probes for same provider
_CAPACITY_CHECK_THRESHOLD = 0.1  # skip provider if availability < 10%

_JSON_SCHEMA_PROBE = json.dumps(
    {
        "type": "object",
        "properties": {"result": {"type": "string"}},
        "required": ["result"],
        "additionalProperties": False,
    }
)


class CapabilityProber:
    def __init__(
        self,
        lifecycle: "Lifecycle",
        state: "StateLayer",
        overrides: "OverrideStore",
        background: "BackgroundLoop",
    ) -> None:
        self._lifecycle = lifecycle
        self._state = state
        self._overrides = overrides
        self._background = background
        self._probed: set[RouteKey] = set()
        self._running = False

        # ── Phase 6.2: Concurrency controls ───────────────────────────
        self._global_sem = asyncio.Semaphore(_GLOBAL_PROBE_LIMIT)
        self._provider_locks: dict[str, asyncio.Lock] = {}
        self._provider_last_probe: dict[str, float] = {}

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._background.submit(self._listen(), name="capability-prober")
        log.info("Capability prober started (autonomous tasting active)")

    async def stop(self) -> None:
        self._running = False

    async def _listen(self) -> None:
        async for delta in self._state.registry.subscribe():
            if not self._running:
                break
            for route in delta.added:
                if route.key in self._probed:
                    continue

                # Check if route lacks advanced capabilities
                has_advanced = bool(
                    route.capabilities
                    & (Capability.TOOLS | Capability.JSON_SCHEMA | Capability.JSON_MODE)
                )
                if not has_advanced:
                    # Skip non-chat (image/video/audio) models: probing them
                    # only produces bad_request noise and wastes API quota.
                    if not should_probe_capabilities(route):
                        self._probed.add(route.key)
                        continue
                    self._probed.add(route.key)
                    self._background.submit(
                        self._probe_route_throttled(route), name=f"cap-taste-{route.key}"
                    )

    async def _probe_route_throttled(self, route) -> None:
        """Wrapped probe with global + per-provider concurrency control."""
        # Final guard: never probe non-chat media models.
        if not should_probe_capabilities(route):
            return

        # ── Global concurrency limit ──────────────────────────────────
        async with self._global_sem:
            # ── Per-provider serialization ────────────────────────────
            provider = str(route.provider)
            if provider not in self._provider_locks:
                self._provider_locks[provider] = asyncio.Lock()

            async with self._provider_locks[provider]:
                # ── Capacity check ────────────────────────────────────
                availability = self._state.budgets.availability(route.provider)
                if availability < _CAPACITY_CHECK_THRESHOLD:
                    log.debug(
                        "Skipping probe for %s: provider availability %.2f < %.2f",
                        route.key,
                        availability,
                        _CAPACITY_CHECK_THRESHOLD,
                    )
                    return

                # ── Key availability check ────────────────────────────
                usable = self._state.keys.usable_count(route.provider)
                if usable == 0:
                    log.debug(
                        "Skipping probe for %s: no usable keys for %s",
                        route.key,
                        provider,
                    )
                    return

                # ── Inter-probe pacing ────────────────────────────────
                now = float(now_mono())
                last = self._provider_last_probe.get(provider, 0.0)
                elapsed = now - last
                if elapsed < _INTER_PROBE_DELAY_S:
                    await asyncio.sleep(_INTER_PROBE_DELAY_S - elapsed)

                self._provider_last_probe[provider] = float(now_mono())

                # ── Run the actual probe ──────────────────────────────
                await self._probe_route(route)

    async def _probe_route(self, route) -> None:
        try:
            provider, model = parse_route_key(route.key)
        except ValueError:
            return

        # 1. Taste JSON Schema
        if not (route.capabilities & Capability.JSON_SCHEMA):
            if await self._run_probe(provider, model, "json_schema"):
                await self._grant(route.key, Capability.JSON_SCHEMA)

        # 2. Taste JSON Mode
        if not (route.capabilities & Capability.JSON_MODE):
            if await self._run_probe(provider, model, "json_mode"):
                await self._grant(route.key, Capability.JSON_MODE)

        # 3. Taste Tools
        if not (route.capabilities & Capability.TOOLS):
            if await self._run_probe(provider, model, "tools"):
                await self._grant(route.key, Capability.TOOLS)

    async def _run_probe(self, provider, model, kind: str) -> bool:
        now = now_mono()
        req_id = RequestId(f"taste-{kind}-{now}")

        if kind == "json_schema":
            req = CanonicalRequest(
                id=req_id,
                tenant=_CAP_PROBE_TENANT,
                session=_CAP_PROBE_SESSION,
                received_at=now,
                deadline=now + duration(15.0),
                system=Content.text("Respond with valid JSON matching the schema."),
                messages=(Message(role="user", content=Content.text("Say 'ok'")),),
                tools=(),
                tool_choice=None,
                response_format=ResponseFormatJsonSchema(
                    name="probe", schema_json=_JSON_SCHEMA_PROBE, strict=True
                ),
                sampling=SamplingParams(max_tokens=32, temperature=0.0),
                stream=False,
                requested_model=model,
                requested_provider=provider,
                workload=WorkloadClass.PROBE,
                bypass_cache=True,
                bypass_fast_path=True,
            )
        elif kind == "json_mode":
            req = CanonicalRequest(
                id=req_id,
                tenant=_CAP_PROBE_TENANT,
                session=_CAP_PROBE_SESSION,
                received_at=now,
                deadline=now + duration(15.0),
                system=Content.empty(),
                messages=(Message(role="user", content=Content.text('Return {"result":"ok"}')),),
                tools=(),
                tool_choice=None,
                response_format=ResponseFormatJsonObject(),
                sampling=SamplingParams(max_tokens=32, temperature=0.0),
                stream=False,
                requested_model=model,
                requested_provider=provider,
                workload=WorkloadClass.PROBE,
                bypass_cache=True,
                bypass_fast_path=True,
            )
        else:  # tools
            req = CanonicalRequest(
                id=req_id,
                tenant=_CAP_PROBE_TENANT,
                session=_CAP_PROBE_SESSION,
                received_at=now,
                deadline=now + duration(15.0),
                system=Content.empty(),
                messages=(Message(role="user", content=Content.text("Use the echo tool.")),),
                tools=(
                    Tool(
                        name="echo",
                        description="Echo",
                        parameters_json='{"type":"object","properties":{"text":{"type":"string"}}}',
                    ),
                ),
                tool_choice=ToolChoiceRequired(),
                response_format=ResponseFormatJsonObject(),
                sampling=SamplingParams(max_tokens=64, temperature=0.0),
                stream=False,
                requested_model=model,
                requested_provider=provider,
                workload=WorkloadClass.PROBE,
                bypass_cache=True,
                bypass_fast_path=True,
            )

        try:
            result = await self._lifecycle.serve(req)
            text = result.response.content.text_only().strip()
            if not text:
                return False

            if kind == "json_schema":
                obj = json.loads(text)
                return isinstance(obj, dict) and "result" in obj
            elif kind == "json_mode":
                json.loads(text)
                return True
            else:  # tools
                return result.response.finish_reason == "tool_calls"
        except Exception:
            return False

    async def _grant(self, route_key: RouteKey, cap: Capability) -> None:
        log.info("Autonomous taste: granted %s to %s", cap.name, route_key)
        await self._overrides.grant(route_key, cap)
        await self._state.registry.apply_capability_override(route_key, add=cap)
