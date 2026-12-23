"""
Construct the orchestration layer.

Single entry: build_orchestration(state_layer, brain, settings) returns
a Lifecycle ready to handle serve() / serve_stream().

Phase 1 change: The hardcoded openai_compat_providers dict (18 entries)
is eliminated. Provider configs are now built from the unified
effects.provider_registry.PROVIDER_ENDPOINTS registry.
"""

from __future__ import annotations

import concurrent.futures
import logging

from brain.router import Brain
from effects.adapters.openai_compat import OpenAICompatConfig
from effects.adapters.registry import AdapterRegistry
from effects.learning.shadow import ShadowMirror
from effects.provider_registry import iter_openai_compat_endpoints
from ops.http_client import HTTPClient
from ops.settings import Settings
from orchestration.degradation.pipeline import DegradationPipeline
from orchestration.executor import Executor
from orchestration.lifecycle import Lifecycle
from orchestration.stream_mux import make_stream_mux_factory
from orchestration.tokenize.registry import TokenizerRegistry
from state.wire import StateLayer
from telemetry.replay import ReplaySink

__all__ = ["build_orchestration"]

log = logging.getLogger(__name__)


def build_orchestration(
    *,
    state: StateLayer,
    brain: Brain,
    settings: Settings,
    http: HTTPClient,
    background=None,
    shadow: ShadowMirror | None = None,
    replay_sink: ReplaySink | None = None,
    cpu_executor: concurrent.futures.ThreadPoolExecutor | None = None,
) -> Lifecycle:
    # ── 1.1: Build OpenAICompatConfig map from unified registry ────────
    # Previously this was a hardcoded dict of 18 entries that could drift
    # from _DISCOVERY_URLS and _PROBE_URLS. Now it's derived from the
    # single source of truth.
    openai_compat_providers: dict[str, OpenAICompatConfig] = {
        str(ep.name): OpenAICompatConfig(
            base_url=ep.base_url,
            quirks=ep.quirks,
        )
        for ep in iter_openai_compat_endpoints()
    }

    log.debug(
        "Orchestration wiring: %d OpenAI-compat providers from registry",
        len(openai_compat_providers),
    )

    adapters = AdapterRegistry(http, openai_compat_providers, state.rates)
    tokenizers = TokenizerRegistry()
    degradation = DegradationPipeline()
    stream_mux_factory = make_stream_mux_factory(strip_thinking=True)

    executor = Executor(
        adapters=adapters,
        state=state,
        degradation=degradation,
        stream_mux_factory=stream_mux_factory,
        hedge_enabled=settings.hedging.enabled,
        ttft_multiplier=settings.hedging.ttft_multiplier,
        ttft_max_s=settings.hedging.ttft_max_s,
        max_hedge_cost_usd=settings.hedging.max_hedge_cost_usd,
        hedge_blocked_workloads=frozenset(
            w.strip() for w in settings.hedging.hedge_blocked_workloads.split(",") if w.strip()
        ),
    )

    lifecycle = Lifecycle(
        brain=brain,
        state=state,
        executor=executor,
        tokenizers=tokenizers,
        background=background,
        replay_sink=replay_sink,
        cpu_executor=cpu_executor,
    )

    if shadow is not None:
        lifecycle.attach_shadow(shadow)

    return lifecycle
