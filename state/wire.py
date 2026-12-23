"""
Construct the State layer from settings.

This is the single place that knows how the State components fit together.
The orchestrator receives just the StateBus and BudgetService references;
everything else is wired up internally.
"""

from __future__ import annotations

import asyncio
import logging

from effects.discovery import ModelDiscovery
from effects.learning.shadow import SHADOW_TENANT
from kernel.identity import ProviderName, RouteKey, parse_route_key
from kernel.types import Route
from ops.http_client import HTTPClient
from ops.settings import Settings
from state.budgets import BudgetService
from state.bus import RouteStateProjector, StateBus
from state.cache import QualityAwareCache
from state.circuits import InMemoryCircuitRegistry
from state.keys import InMemoryKeyVault, ProviderKeyConfig
from state.overrides import OverrideStore, load_override_store
from state.persistence.event_stream import EventStream
from state.rates import (
    InMemoryRateLimiter,
    ProviderRateConfig,
)
from state.routes import CapabilitiesKB, InMemoryRouteRegistry, ProvidersConfig
from state.tenants import InMemoryTenantRegistry
from telemetry.feedback import FeedbackObserver

__all__ = ["StateLayer", "build_state_layer"]


log = logging.getLogger(__name__)


class StateLayer:
    def __init__(
        self,
        *,
        registry: InMemoryRouteRegistry,
        circuits: InMemoryCircuitRegistry,
        keys: InMemoryKeyVault,
        rates: InMemoryRateLimiter,
        budgets: BudgetService,
        tenants: InMemoryTenantRegistry,
        cache: QualityAwareCache,
        bus: StateBus,
        events: EventStream,
        projector: RouteStateProjector,
        observer: FeedbackObserver | None = None,
        overrides: OverrideStore | None = None,
        discovery: ModelDiscovery | None = None,
    ) -> None:
        self.registry = registry
        self.circuits = circuits
        self.keys = keys
        self.rates = rates
        self.budgets = budgets
        self.tenants = tenants
        self.cache = cache
        self.bus = bus
        self.events = events
        self.projector = projector
        self.observer = observer if observer is not None else FeedbackObserver(history_capacity=1)
        self.overrides = overrides
        self.discovery = discovery

    def prune_removed_routes(self, removed: tuple[RouteKey, ...]) -> None:
        for key in removed:
            self.circuits.evict(key)
            try:
                provider, model = parse_route_key(key)
            except ValueError:
                continue
            self.rates.evict_model(provider, model)

    def seed_new_routes(self, added: tuple[Route, ...]) -> None:
        """Hook for RouteStateProjector to inherit sibling state (Phase 6.1)."""
        if added:
            self.projector.seed_lineage(added, self.registry)

    async def open(self) -> None:
        await self.cache.open()
        await self.events.open()

    async def close(self) -> None:
        try:
            snap = self.projector.snapshot_for_persist()  # loop thread
            await asyncio.to_thread(self.projector.persist, snap)  # thread I/O
        except Exception:
            log.exception("Final projector persist failed")
        await self.events.close()
        await self.cache.close()


async def build_state_layer(settings: Settings, http: HTTPClient) -> StateLayer:
    providers_cfg = ProvidersConfig.load(settings.storage.config_dir / "providers.yaml")
    caps_kb = CapabilitiesKB.load(settings.storage.config_dir / "capabilities.yaml")
    overrides = load_override_store(settings.storage.overrides_dir)

    registry = InMemoryRouteRegistry(providers_cfg, caps_kb, http, overrides=overrides)
    circuits = InMemoryCircuitRegistry()

    key_configs: dict[ProviderName, ProviderKeyConfig] = {}
    rate_configs: dict[ProviderName, ProviderRateConfig] = {}
    for prov_name, entry in providers_cfg.providers.items():
        key_configs[prov_name] = ProviderKeyConfig(
            provider=prov_name,
            api_keys=entry.api_keys,
            public=entry.public,
        )
        rate_configs[prov_name] = ProviderRateConfig(
            provider=prov_name,
            rate_per_sec=entry.rate_per_sec,
            burst=entry.burst,
            limits=entry.limits,
            model_limits=entry.model_limits,
            rate_limit_group=entry.rate_limit_group,
            concurrency_limit=entry.concurrency_limit,
            telemetry_profile=entry.telemetry_profile,
        )

    keys = InMemoryKeyVault(key_configs)
    rates = InMemoryRateLimiter(rate_configs)
    budgets = BudgetService(
        keys,
        rates,
        circuits,
        on_route_permanent_failure=registry.deprecate_route,
    )
    for prov_name, entry in providers_cfg.providers.items():
        budgets.register_provider(
            prov_name,
            public=entry.public,
            concurrency_limit=entry.concurrency_limit,
        )

    tenants = InMemoryTenantRegistry.load(settings.storage.config_dir / "tenants.yaml")
    tenants.register_shadow_tenant(SHADOW_TENANT)
    cache = QualityAwareCache(
        cache_dir=settings.storage.cache_dir,
        ttl_s=3600.0,
    )

    observer = FeedbackObserver(history_capacity=200)
    projector = RouteStateProjector(
        persist_path=settings.storage.data_dir / "route_states.json",
        observer=observer,
    )
    bus = StateBus(
        registry,
        circuits,
        tenants,
        projector,
        snapshot_min_interval_s=settings.telemetry.snapshot_min_interval_s,
    )
    events = EventStream(settings.storage.event_log_path)

    discovery = ModelDiscovery(
        http,
        keys,
        providers_cfg,
        cache_path=settings.storage.data_dir / "discovery_cache.json",
    )

    # ── 3.1: Two-phase boot ────────────────────────────────────────────
    # Discovery is NO LONGER awaited here. The registry already holds static
    # routes built from providers.yaml in __init__, so the gateway can start
    # serving immediately. Live model discovery is backfilled asynchronously
    # by the boot-discovery task in edge/app.py (BackgroundLoop), which calls
    # state.registry.refresh(state.discovery) off the serving path.

    layer = StateLayer(
        registry=registry,
        circuits=circuits,
        keys=keys,
        rates=rates,
        budgets=budgets,
        tenants=tenants,
        cache=cache,
        bus=bus,
        events=events,
        projector=projector,
        observer=observer,
        overrides=overrides,
        discovery=discovery,
    )
    await layer.open()
    return layer
