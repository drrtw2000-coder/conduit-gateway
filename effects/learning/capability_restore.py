"""
Capability Auto-Restore — re-probes revoked capabilities on exponential backoff.

Each restoration is a two-step process:
1. Probe the route with a capability-specific test request.
2. If the probe succeeds, grant the capability via the OverrideStore.

Backoff grows exponentially after each failure, and resets after success.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

from kernel.clock import duration, now_mono
from kernel.identity import RequestId, RouteKey, SessionId, TenantId, parse_route_key
from kernel.schema import matches_schema
from kernel.types import (
    CanonicalRequest,
    Capability,
    Content,
    Message,
    NormalizedResponse,
    ResponseFormatJsonObject,
    ResponseFormatJsonSchema,
    SamplingParams,
    Tool,
    ToolChoiceRequired,
    ToolUsePart,
    WorkloadClass,
)

from ._filters import should_probe_capabilities

if TYPE_CHECKING:
    from ops.background import BackgroundLoop
    from orchestration.results import Result
    from state.overrides import OverrideStore
    from state.wire import StateLayer

__all__ = ["CapabilityRestorer"]


class _Lifecycle(Protocol):
    async def serve(self, request: CanonicalRequest) -> "Result": ...


log = logging.getLogger(__name__)

_CAP_PROBE_TENANT = TenantId("eval")
_CAP_PROBE_SESSION = SessionId("cap-restore")
_JSON_SCHEMA_PROMPT = (
    "You are a helpful assistant. Always respond with valid JSON matching the schema."
)
_JSON_MODE_PROMPT = 'Return a JSON object with key "result" and value "ok"'

_CHECK_INTERVAL_S = 60.0
_JSON_SCHEMA_PROBE = json.dumps(
    {
        "type": "object",
        "properties": {"result": {"type": "string"}},
        "required": ["result"],
        "additionalProperties": False,
    }
)

_RESTORABLE_CAPS: dict[Capability, str] = {
    Capability.JSON_SCHEMA: "JSON_SCHEMA",
    Capability.JSON_MODE: "JSON_MODE",
    Capability.TOOLS: "TOOLS",
}


def _json_schema_probe() -> CanonicalRequest:
    now = now_mono()
    return CanonicalRequest(
        id=RequestId(f"cap-probe-jsonschema-{now}"),
        tenant=_CAP_PROBE_TENANT,
        session=_CAP_PROBE_SESSION,
        received_at=now,
        deadline=now + duration(30.0),
        system=Content.text(_JSON_SCHEMA_PROMPT),
        messages=(Message(role="user", content=Content.text("Say 'ok'")),),
        tools=(),
        tool_choice=None,  # type: ignore[arg-type]
        response_format=ResponseFormatJsonSchema(
            name="probe_result",
            schema_json=_JSON_SCHEMA_PROBE,
            strict=True,
        ),
        sampling=SamplingParams(max_tokens=64, temperature=0.0),
        stream=False,
        requested_model=None,
        requested_provider=None,
        workload=WorkloadClass.PROBE,
    )


def _json_mode_probe() -> CanonicalRequest:
    now = now_mono()
    return CanonicalRequest(
        id=RequestId(f"cap-probe-jsonmode-{now}"),
        tenant=_CAP_PROBE_TENANT,
        session=_CAP_PROBE_SESSION,
        received_at=now,
        deadline=now + duration(30.0),
        system=Content.empty(),
        messages=(Message(role="user", content=Content.text(_JSON_MODE_PROMPT)),),
        tools=(),
        tool_choice=None,  # type: ignore[arg-type]
        response_format=ResponseFormatJsonObject(),
        sampling=SamplingParams(max_tokens=64, temperature=0.0),
        stream=False,
        requested_model=None,
        requested_provider=None,
        workload=WorkloadClass.PROBE,
    )


def _tools_probe() -> CanonicalRequest:
    now = now_mono()
    return CanonicalRequest(
        id=RequestId(f"cap-probe-tools-{now}"),
        tenant=_CAP_PROBE_TENANT,
        session=_CAP_PROBE_SESSION,
        received_at=now,
        deadline=now + duration(30.0),
        system=Content.empty(),
        messages=(Message(role="user", content=Content.text("Use the echo tool to say 'ok'")),),
        tools=(
            Tool(
                name="echo",
                description="Echo back the input",
                parameters_json=json.dumps(
                    {
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                        "required": ["text"],
                    }
                ),
            ),
        ),
        tool_choice=ToolChoiceRequired(),
        response_format=ResponseFormatJsonObject(),
        sampling=SamplingParams(max_tokens=128, temperature=0.0),
        stream=False,
        requested_model=None,
        requested_provider=None,
        workload=WorkloadClass.PROBE,
    )


class CapabilityRestorer:
    """Re-probes revoked capabilities on exponential backoff."""

    def __init__(
        self,
        lifecycle: _Lifecycle,
        state: "StateLayer",
        overrides: "OverrideStore",
        background: "BackgroundLoop",
        base_backoff_s: float = 3600.0,
        max_backoff_s: float = 7 * 24 * 3600.0,
        jitter_ratio: float = 0.10,
    ) -> None:
        self._lifecycle = lifecycle
        self._state = state
        self._overrides = overrides
        self._background = background
        self._base_backoff_s = base_backoff_s
        self._max_backoff_s = max_backoff_s
        self._jitter_ratio = jitter_ratio
        self._running = False
        # route_key -> capability -> next_probe_time
        self._schedule: dict[RouteKey, dict[Capability, float]] = {}
        self._failures: dict[tuple[RouteKey, Capability], int] = {}

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._background.submit(self._run(), name="capability-restorer")
        log.info("Capability restorer started")

    async def stop(self) -> None:
        self._running = False

    async def _run(self) -> None:
        while self._running:
            try:
                await self._check()
            except Exception:
                log.exception("Capability restorer check failed")
            await asyncio.sleep(_CHECK_INTERVAL_S)

    async def _check(self) -> None:
        now = float(now_mono())

        # Find routes that have revoked capabilities
        snapshot = self._state.bus.snapshot()
        overrides = self._overrides.all()

        for sr in snapshot.routes:
            route = sr.route

            # Skip non-chat (image/video/audio) models: they do not expose a
            # chat endpoint, so probing them only produces bad_request noise.
            if not should_probe_capabilities(route):
                continue

            route_overrides = overrides.get(route.key)

            # Check each restorable capability
            for cap, cap_name in _RESTORABLE_CAPS.items():
                # Is this capability currently revoked?
                if route_overrides and (route_overrides.remove.value & cap.value) == cap.value:
                    # Is it time to probe?
                    next_probe = self._schedule.get(route.key, {}).get(cap, 0.0)
                    if now < next_probe:
                        continue
                    # Probe
                    self._background.submit(
                        self._probe_and_maybe_restore(route.key, cap, cap_name),
                        name=f"cap-restore-{route.key}-{cap_name}",
                    )

    async def _probe_and_maybe_restore(
        self,
        route_key: RouteKey,
        cap: Capability,
        cap_name: str,
    ) -> None:
        """Probe a capability and restore it if successful."""
        try:
            probe_request = self._build_probe(route_key, cap)
            # T5-A: marshal the serve() call back to the serving loop.
            if self._background is not None:
                result = await self._background.run_on_serving_loop(
                    self._lifecycle.serve(probe_request)
                )
            else:
                result = await self._lifecycle.serve(probe_request)

            if self._probe_successful(cap, result.response):
                log.info(
                    "Capability %s restored for route %s after successful probe",
                    cap_name,
                    route_key,
                )
                await self._overrides.grant(route_key, cap)
                await self._state.registry.apply_capability_override(route_key, add=cap)
                self._failures.pop((route_key, cap), None)
                if route_key in self._schedule:
                    self._schedule[route_key].pop(cap, None)
                    if not self._schedule[route_key]:
                        del self._schedule[route_key]
            else:
                log.warning("Capability %s probe failed for route %s", cap_name, route_key)
                self._backoff(route_key, cap)

        except Exception:
            log.exception("Capability %s probe failed for route %s with error", cap_name, route_key)
            self._backoff(route_key, cap)

    def _build_probe(self, route_key: RouteKey, cap: Capability) -> CanonicalRequest:
        if cap == Capability.JSON_SCHEMA:
            request = _json_schema_probe()
        elif cap == Capability.JSON_MODE:
            request = _json_mode_probe()
        elif cap == Capability.TOOLS:
            request = _tools_probe()
        else:
            raise ValueError(f"Unsupported capability for probe: {cap}")

        try:
            provider, model = parse_route_key(route_key)
        except ValueError as exc:
            raise ValueError(f"invalid route key for probe: {route_key}") from exc

        return replace(
            request,
            requested_provider=provider,
            requested_model=model,
            capability_requirement=cap,
            bypass_cache=True,
            bypass_fast_path=True,
        )

    def _probe_successful(self, cap: Capability, response: NormalizedResponse) -> bool:
        """Check if the probe response indicates the capability works."""
        text = response.content.text_only().strip()
        if not text:
            return False

        if cap == Capability.JSON_SCHEMA:
            try:
                obj = json.loads(text)
                return matches_schema(obj, _JSON_SCHEMA_PROBE)
            except json.JSONDecodeError:
                return False

        if cap == Capability.JSON_MODE:
            try:
                json.loads(text)
                return True
            except json.JSONDecodeError:
                return False

        if cap == Capability.TOOLS:
            if response.finish_reason == "tool_calls":
                return True
            return any(isinstance(part, ToolUsePart) for part in response.content.parts)

        return True

    def _backoff(self, route_key: RouteKey, cap: Capability) -> None:
        """Apply exponential backoff with jitter."""
        now = float(now_mono())
        if route_key not in self._schedule:
            self._schedule[route_key] = {}

        failures = self._failures.get((route_key, cap), 0) + 1
        self._failures[(route_key, cap)] = failures
        backoff = min(
            self._base_backoff_s * (2 ** (failures - 1)),
            self._max_backoff_s,
        )
        jitter = backoff * self._jitter_ratio * random.random()
        next_probe = now + backoff + jitter
        self._schedule[route_key][cap] = next_probe
        log.info(
            "Backoff for %s/%s: next probe in %.0fs (attempt %d)",
            route_key,
            cap.name,
            backoff + jitter,
            failures,
        )
