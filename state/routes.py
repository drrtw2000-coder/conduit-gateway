"""
RouteRegistry: the static catalog of routes.

Loads providers.yaml and capabilities.yaml at construction. Builds
immutable Route objects. Discovery (provider /models endpoints)
runs explicitly via refresh(); each refresh produces a RegistryDelta
that subscribers consume to invalidate fast-path caches.

Unlike v1, this does NOT mutate Route objects to apply overrides. Overrides
live in a separate OverrideStore consulted by Brain at scoring time.
"""

from __future__ import annotations

import asyncio
import fnmatch
import logging
import os
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import AsyncIterator, Final, Iterator, Sequence

import yaml

from kernel.clock import Monotonic, now_mono
from kernel.concurrency import BoundedAsyncQueue, OverflowPolicy
from kernel.identity import ModelName, ProviderName, RouteKey, make_route_key, parse_route_key
from kernel.telemetry import TelemetryProfile
from kernel.types import Capability, CostModel, Route
from ops.http_client import HTTPClient
from state.overrides import CapabilityOverride, OverrideStore
from state.protocols import ModelDiscovery, RegistryDelta
from state.rates import ProviderLimits, RateLimitsConfig

__all__ = ["CapabilitiesKB", "InMemoryRouteRegistry", "ProvidersConfig", "RateLimitsConfig"]


log = logging.getLogger(__name__)

_ABSENCE_THRESHOLD: Final[int] = 3
_DEPRECATION_GRACE_S: Final[float] = 300.0  # 5 minutes
_DISCOVERY_TIMEOUT_S: Final[float] = 8.0
# How long a runtime deprecation resists the discovery cancel-on-reappear
# logic. A provider may keep listing a model that its serving API rejects;
# after this TTL the next refresh re-enables the route for a re-probe
# (the circuit breaker paces any further failures).
_RUNTIME_REPROBE_S: Final[float] = 3600.0  # 1 hour


@dataclass(frozen=True, slots=True)
class DiscoveryFilterConfig:
    """Per-provider model filtering rules applied after discovery."""

    include_patterns: tuple[str, ...] = ()
    exclude_patterns: tuple[str, ...] = ()
    max_models: int | None = None


@dataclass(frozen=True, slots=True)
class ProviderEntry:
    name: ProviderName
    api_keys: tuple[str, ...]
    rate_per_sec: float
    burst: int
    public: bool
    limits: RateLimitsConfig = field(default_factory=ProviderLimits)
    model_limits: dict[ModelName, RateLimitsConfig] = field(default_factory=dict)
    telemetry_profile: TelemetryProfile = TelemetryProfile.NONE
    rate_limit_group: str = ""
    concurrency_limit: int | None = None
    # ── Phase 2.5: Discovery filter config ────────────────────────────
    discovery_filters: DiscoveryFilterConfig = field(default_factory=DiscoveryFilterConfig)


@dataclass(frozen=True, slots=True)
class ProvidersConfig:
    providers: dict[ProviderName, ProviderEntry]
    keyed_models: dict[ProviderName, tuple[ModelName, ...]]

    @classmethod
    def load(cls, path: Path) -> "ProvidersConfig":
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        providers: dict[ProviderName, ProviderEntry] = {}
        for name, d in (data.get("providers") or {}).items():
            env_keys = [str(k) for k in (d.get("env_keys") or [])]
            keys: list[str] = []
            for ev in env_keys:
                raw = os.environ.get(ev, "")
                keys.extend(k.strip() for k in raw.split(",") if k.strip())
            profile_str = str(d.get("telemetry_profile", "none")).lower()
            try:
                telemetry_profile = TelemetryProfile(profile_str)
            except ValueError:
                telemetry_profile = TelemetryProfile.NONE

            # ── Phase 2.5: Parse discovery filter config ──────────────
            discovery_cfg = d.get("discovery", {})
            discovery_filters = DiscoveryFilterConfig(
                include_patterns=tuple(str(p) for p in discovery_cfg.get("include_patterns", [])),
                exclude_patterns=tuple(str(p) for p in discovery_cfg.get("exclude_patterns", [])),
                max_models=discovery_cfg.get("max_models"),
            )

            providers[ProviderName(name)] = ProviderEntry(
                name=ProviderName(name),
                api_keys=tuple(keys),
                rate_per_sec=float(d.get("rate_per_sec", 3.0)),
                burst=int(d.get("burst", 6)),
                public=bool(d.get("public", False)),
                limits=_parse_limits(d.get("limits", {})),
                model_limits={
                    ModelName(m): _parse_limits(lim)
                    for m, lim in (d.get("model_limits") or {}).items()
                },
                telemetry_profile=telemetry_profile,
                rate_limit_group=str(d.get("rate_limit_group") or name),
                concurrency_limit=d.get("concurrency_limit"),
                discovery_filters=discovery_filters,
            )
        keyed_models: dict[ProviderName, tuple[ModelName, ...]] = {}
        for name, models in (data.get("keyed_models") or {}).items():
            if isinstance(models, list):
                keyed_models[ProviderName(name)] = tuple(ModelName(m) for m in models)
        return cls(providers=providers, keyed_models=keyed_models)


def _parse_limits(d: dict) -> RateLimitsConfig:
    if not d:
        return ProviderLimits()
    return ProviderLimits(
        rpm=d.get("rpm"),
        tpm=d.get("tpm"),
        rpd=d.get("rpd"),
        tpd=d.get("tpd"),
        scope=d.get("scope", "per_key"),
    )


@dataclass(frozen=True, slots=True)
class _CapRule:
    pattern: str
    cap_adds: Capability
    cap_removes: Capability
    advertised_context: int | None
    honest_context: int | None
    adapter_name: str | None
    iq: int | None
    input_per_1m_usd: float | None
    output_per_1m_usd: float | None
    max_output_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class _CapDefaults:
    capabilities: Capability
    advertised_context: int
    honest_context: int
    adapter_name: str
    iq: int
    input_per_1m_usd: float
    output_per_1m_usd: float
    max_output_tokens: int | None = None


class CapabilitiesKB:
    def __init__(self, defaults: _CapDefaults, rules: list[_CapRule]) -> None:
        self._defaults = defaults
        self._rules = rules

    @classmethod
    def load(cls, path: Path) -> "CapabilitiesKB":
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        d = data.get("defaults", {})
        defaults = _CapDefaults(
            capabilities=Capability.parse(d.get("capabilities", ["CHAT", "STREAMING"])),
            advertised_context=int(d.get("advertised_context", 32000)),
            honest_context=int(d.get("honest_context", 16000)),
            max_output_tokens=int(d["max_output_tokens"]) if "max_output_tokens" in d else None,
            adapter_name=str(d.get("adapter", "openai_compat")),
            iq=int(d.get("iq", 50)),
            input_per_1m_usd=float(d.get("input_per_1m_usd", 0.0)),
            output_per_1m_usd=float(d.get("output_per_1m_usd", 0.0)),
        )
        rules: list[_CapRule] = []
        for r in data.get("rules", []) or []:
            adds = Capability.NONE
            removes = Capability.NONE
            for tok in r.get("capabilities", []) or []:
                t = str(tok).strip()
                if t.startswith("+"):
                    adds |= Capability.parse([t[1:]])
                elif t.startswith("-"):
                    removes |= Capability.parse([t[1:]])
                else:
                    adds |= Capability.parse([t])
            rules.append(
                _CapRule(
                    pattern=str(r["match"]),
                    cap_adds=adds,
                    cap_removes=removes,
                    advertised_context=(
                        int(r["advertised_context"]) if "advertised_context" in r else None
                    ),
                    honest_context=(int(r["honest_context"]) if "honest_context" in r else None),
                    max_output_tokens=(
                        int(r["max_output_tokens"]) if "max_output_tokens" in r else None
                    ),
                    adapter_name=str(r["adapter"]) if "adapter" in r else None,
                    iq=int(r["iq"]) if "iq" in r else None,
                    input_per_1m_usd=(
                        float(r["input_per_1m_usd"]) if "input_per_1m_usd" in r else None
                    ),
                    output_per_1m_usd=(
                        float(r["output_per_1m_usd"]) if "output_per_1m_usd" in r else None
                    ),
                )
            )
        return cls(defaults, rules)

    def resolve(self, key: RouteKey) -> Route:
        caps = self._defaults.capabilities
        adv = self._defaults.advertised_context
        honest = self._defaults.honest_context
        max_out = self._defaults.max_output_tokens
        adapter = self._defaults.adapter_name
        iq = self._defaults.iq
        in_cost = self._defaults.input_per_1m_usd
        out_cost = self._defaults.output_per_1m_usd
        s = str(key)
        for rule in self._rules:
            # CRITICAL FIX: Use fnmatchcase to guarantee deterministic, case-sensitive
            # matching across all operating systems (prevents silent capability drops on Linux).
            if not fnmatch.fnmatchcase(s, rule.pattern):
                continue
            caps |= rule.cap_adds
            caps &= ~rule.cap_removes
            if rule.advertised_context is not None:
                adv = rule.advertised_context
            if rule.honest_context is not None:
                honest = rule.honest_context
            if rule.max_output_tokens is not None:
                max_out = rule.max_output_tokens
            if rule.adapter_name is not None:
                adapter = rule.adapter_name
            if rule.iq is not None:
                iq = rule.iq
            if rule.input_per_1m_usd is not None:
                in_cost = rule.input_per_1m_usd
            if rule.output_per_1m_usd is not None:
                out_cost = rule.output_per_1m_usd
        provider, model = parse_route_key(key)
        return Route(
            key=key,
            provider=provider,
            model=model,
            capabilities=caps,
            advertised_context=adv,
            honest_context=min(honest, adv),
            max_output_tokens=max_out,
            adapter_name=adapter,
            iq_curated=iq,
            cost=CostModel(input_per_1m_usd=in_cost, output_per_1m_usd=out_cost),
        )


@dataclass(frozen=True, slots=True)
class _Delta:
    added: tuple[Route, ...]
    removed: tuple[RouteKey, ...]
    modified: tuple[Route, ...]


class InMemoryRouteRegistry:
    def __init__(
        self,
        providers: ProvidersConfig,
        capabilities: CapabilitiesKB,
        http: HTTPClient,
        overrides: OverrideStore | None = None,
    ) -> None:
        self._providers = providers
        self._caps = capabilities
        self._http = http
        self._overrides = overrides
        self._routes: dict[RouteKey, Route] = {}
        self._version = 0
        self._subscribers: list[BoundedAsyncQueue[RegistryDelta]] = []
        self._discovery_absence: dict[ProviderName, dict[ModelName, int]] = {}
        self._deprecated_models: dict[RouteKey, Monotonic] = {}
        # Routes disabled at runtime by the serving path (deprecate_route).
        self._runtime_deprecated: dict[RouteKey, Monotonic] = {}
        self._last_discovery: dict[ProviderName, frozenset[ModelName]] = {}
        # ── Phase 5.1: Discovery metadata ─────────────────────────────
        self._discovery_metadata: dict[RouteKey, object] | None = None
        self._rebuild_static()

    # ----- Protocol contract --------------------------------------------

    def all(self) -> Sequence[Route]:
        return tuple(self._routes.values())

    def iter_routes(self) -> Iterator[Route]:
        return iter(self._routes.values())

    def get(self, key: RouteKey) -> Route | None:
        return self._routes.get(key)

    def telemetry_profile(self, provider: ProviderName) -> TelemetryProfile:
        entry = self._providers.providers.get(provider)
        return entry.telemetry_profile if entry else TelemetryProfile.NONE

    def rate_limit_group(self, provider: ProviderName) -> str:
        entry = self._providers.providers.get(provider)
        return entry.rate_limit_group if entry else str(provider)

    def version(self) -> int:
        return self._version

    def deprecate_route(self, key: RouteKey, reason: str) -> bool:
        """Runtime deprecation: disable a route the serving path proved dead.

        Called (via BudgetService) when a route fails with a route-fatal
        error — e.g. MODEL_GONE ("not a valid model ID") or repeated
        PROVIDER_BLOCKED. The route is disabled immediately; the router
        filter drops ``enabled=False`` routes, so it stops being selected
        without waiting for the next discovery cycle.

        Semantics on subsequent refreshes:
          - If discovery still lists the model, the deprecation is NOT
            cancelled until ``_RUNTIME_REPROBE_S`` has elapsed (the
            provider listing alone is not proof the model works). After
            the TTL the route is re-enabled for a re-probe.
          - If discovery reports the model absent, the normal
            absence/grace machinery hard-removes it from the catalog.

        Returns True when this call newly disabled the route.
        """
        now = now_mono()
        self._runtime_deprecated[key] = now
        if key in self._deprecated_models:
            return False  # already disabled; no rebuild needed
        self._deprecated_models[key] = now
        self._rebuild_static()
        log.warning("Route %s runtime-deprecated: %s", key, reason)
        return True

    async def refresh(self, discovery: ModelDiscovery | None = None) -> RegistryDelta:
        old = dict(self._routes)
        if discovery is not None:
            # ── 0.2: Overall discovery deadline ──────────────────────────
            try:
                dynamic_models = await asyncio.wait_for(
                    discovery.discover(),
                    timeout=_DISCOVERY_TIMEOUT_S,
                )
            except asyncio.TimeoutError:
                log.warning(
                    "Discovery timed out after %.0fs; using static config",
                    _DISCOVERY_TIMEOUT_S,
                )
                dynamic_models = {}
            except Exception:
                log.exception("Discovery failed unexpectedly; using static config")
                dynamic_models = {}

            # ── 5.1: Ingest discovery metadata ────────────────────────
            if hasattr(discovery, "model_metadata"):
                self._discovery_metadata = discovery.model_metadata

            # ── 2.2: Cache fallback for providers that failed ─────────
            # If live discovery returned nothing for a provider that has
            # a cache, use the cached models as fallback.
            if hasattr(discovery, "get_cached_models"):
                for prov in self._providers.providers:
                    if prov not in dynamic_models:
                        cached = discovery.get_cached_models(prov)
                        if cached:
                            log.info(
                                "Using cached models for %s (%d models)",
                                prov,
                                len(cached),
                            )
                            dynamic_models[prov] = cached

            # ── 0.1a: Merge (union) instead of replace ─────────────────
            for prov, models in dynamic_models.items():
                if not models:
                    continue

                existing = set(self._providers.keyed_models.get(prov, ()))
                discovered = set(models)

                # Cancel deprecation for models that reappeared
                for model in discovered:
                    route_key = make_route_key(prov, model)
                    if route_key in self._deprecated_models:
                        # Runtime deprecations resist instant resurrection:
                        # the provider may still list a model that its
                        # serving API rejects. Re-probe only after the TTL.
                        runtime_at = self._runtime_deprecated.get(route_key)
                        if runtime_at is not None and (
                            float(now_mono()) - float(runtime_at) < _RUNTIME_REPROBE_S
                        ):
                            continue
                        del self._deprecated_models[route_key]
                        self._runtime_deprecated.pop(route_key, None)
                        log.info(
                            "Model %s reappeared in discovery; cancelling deprecation",
                            route_key,
                        )

                # Union merge: static config models are NEVER lost
                merged = existing | discovered
                self._providers.keyed_models[prov] = tuple(merged)

                # ── 0.1b: Consecutive-absence tracking ─────────────────
                # Track absence against the accumulated set of models ever
                # seen from discovery (not merely the previous cycle), so a
                # model that stays absent keeps accruing consecutive absences
                # until it crosses the threshold. Reappearance resets it to 0.
                tracked = set(self._last_discovery.get(prov, frozenset()))
                tracked |= discovered
                absences = self._discovery_absence.setdefault(prov, {})
                for model in tracked:
                    if model in discovered:
                        absences[model] = 0
                    else:
                        absences[model] = absences.get(model, 0) + 1

                self._last_discovery[prov] = frozenset(tracked)

            # ── 0.1c: Deprecate models absent for >= threshold ─────────
            for prov, absences in self._discovery_absence.items():
                for model, count in list(absences.items()):
                    if count >= _ABSENCE_THRESHOLD:
                        route_key = make_route_key(prov, model)
                        if route_key not in self._deprecated_models:
                            self._deprecated_models[route_key] = now_mono()
                            log.info(
                                "Model %s deprecated after %d consecutive discovery absences",
                                route_key,
                                count,
                            )
                        # Discovery absence supersedes a runtime marker:
                        # once the provider stops listing the model, the
                        # normal grace-expiry removal applies.
                        self._runtime_deprecated.pop(route_key, None)
                        # Do NOT remove from keyed_models yet — grace period
                        del absences[model]

            # ── 0.1d: Expire deprecations past the grace period ────────
            now = now_mono()
            expired = [
                key
                for key, deprecated_at in self._deprecated_models.items()
                if float(now) - float(deprecated_at) > _DEPRECATION_GRACE_S
            ]
            for key in expired:
                del self._deprecated_models[key]
                self._runtime_deprecated.pop(key, None)
                try:
                    prov, model = parse_route_key(key)
                except ValueError:
                    continue
                if prov in self._providers.keyed_models:
                    self._providers.keyed_models[prov] = tuple(
                        m for m in self._providers.keyed_models[prov] if m != model
                    )
                # Stop tracking the removed model so it is not re-counted.
                if prov in self._last_discovery:
                    self._last_discovery[prov] = self._last_discovery[prov] - {model}
                stale = self._discovery_absence.get(prov)
                if stale is not None:
                    stale.pop(model, None)
                log.info(
                    "Model %s removed after deprecation grace period expired",
                    key,
                )

        self._rebuild_static()
        return self._diff(old, self._routes)

    def subscribe(self) -> AsyncIterator[RegistryDelta]:
        q: BoundedAsyncQueue[RegistryDelta] = BoundedAsyncQueue(
            capacity=16, policy=OverflowPolicy.DROP_OLDEST
        )
        self._subscribers.append(q)
        return self._consume(q)

    async def _consume(self, q: BoundedAsyncQueue[RegistryDelta]) -> AsyncIterator[RegistryDelta]:
        try:
            while True:
                yield await q.get()
        finally:
            with suppress(ValueError):
                self._subscribers.remove(q)

    # ----- Internals -----------------------------------------------------

    def _rebuild_static(self) -> None:
        new_routes: dict[RouteKey, Route] = {}
        for prov_name, models in self._providers.keyed_models.items():
            entry = self._providers.providers.get(prov_name)
            if entry is None:
                continue
            if not entry.api_keys and not entry.public:
                continue
            for m in models:
                key = make_route_key(prov_name, m)
                route = self._apply_overrides(self._caps.resolve(key))

                # ── 5.1: Apply discovery metadata enrichment ──────────
                route = self._apply_discovery_metadata(route)

                # Deprecated routes stay in the table but are disabled
                if key in self._deprecated_models:
                    route = replace(route, enabled=False)
                new_routes[key] = route
        self._routes = new_routes
        self._version += 1

    def _apply_discovery_metadata(self, route: Route) -> Route:
        """Enrich a route with metadata from the last discovery cycle.

        Discovery metadata takes precedence over CapabilitiesKB defaults
        but does NOT override operator-set capability overrides.
        """
        if self._discovery_metadata is None:
            return route

        meta = self._discovery_metadata.get(route.key)
        if meta is None:
            return route

        changes: dict[str, object] = {}

        # Context length enrichment
        if meta.context_length is not None and meta.context_length > route.advertised_context:
            changes["advertised_context"] = meta.context_length
            changes["honest_context"] = min(meta.context_length, route.honest_context)

        # Max output tokens
        if meta.max_output_tokens is not None:
            changes["max_output_tokens"] = meta.max_output_tokens

        # Cost enrichment
        if meta.input_cost_per_1m is not None or meta.output_cost_per_1m is not None:
            new_cost = CostModel(
                input_per_1m_usd=meta.input_cost_per_1m
                if meta.input_cost_per_1m is not None
                else route.cost.input_per_1m_usd,
                output_per_1m_usd=meta.output_cost_per_1m
                if meta.output_cost_per_1m is not None
                else route.cost.output_per_1m_usd,
            )
            changes["cost"] = new_cost

        # Capability enrichment
        caps = route.capabilities
        if meta.supports_tools is True:
            caps |= Capability.TOOLS
        if meta.supports_vision is True:
            caps |= Capability.VISION
        if meta.supports_json_mode is True:
            caps |= Capability.JSON_MODE
        if meta.supports_json_schema is True:
            caps |= Capability.JSON_SCHEMA
        if meta.supports_reasoning is True:
            caps |= Capability.REASONING
        if caps != route.capabilities:
            changes["capabilities"] = caps

        if not changes:
            return route

        return replace(route, **changes)

    def _apply_overrides(self, route: Route) -> Route:
        override = None
        if self._overrides is not None:
            override = self._overrides.get(route.key)
        if override is None:
            return route
        capabilities = (route.capabilities | override.add) & ~override.remove
        return replace(
            route,
            capabilities=capabilities,
        )

    async def apply_capability_override(
        self,
        route_key: RouteKey,
        *,
        add: Capability = Capability.NONE,
        remove: Capability = Capability.NONE,
    ) -> Route | None:
        route = self._routes.get(route_key)
        if route is None:
            return None
        existing = CapabilityOverride(route=route_key)
        if self._overrides is not None:
            existing = self._overrides.get(route_key) or existing
        override = CapabilityOverride(
            route=route_key,
            add=existing.add | add,
            remove=(existing.remove | remove) & ~add,
        )
        if self._overrides is not None:
            await self._overrides.replace(override)
        updated = self._apply_overrides(route)
        old = self._routes[route_key]
        self._routes[route_key] = updated
        self._version += 1
        delta = _Delta(added=(), removed=(), modified=(updated,))
        if old != updated:
            for q in self._subscribers:
                with suppress(Exception):
                    q.put_nowait(delta)
        return updated

    def _diff(self, old: dict[RouteKey, Route], new: dict[RouteKey, Route]) -> RegistryDelta:
        added: list[Route] = []
        removed: list[RouteKey] = []
        modified: list[Route] = []
        for k, r in new.items():
            if k not in old:
                added.append(r)
            elif old[k] != r:
                modified.append(r)
        for k in old:
            if k not in new:
                removed.append(k)
        delta = _Delta(
            added=tuple(added),
            removed=tuple(removed),
            modified=tuple(modified),
        )
        if added or removed or modified:
            for q in self._subscribers:
                with suppress(Exception):
                    q.put_nowait(delta)
        return delta
