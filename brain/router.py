"""
The Brain.

A single entrypoint: select(request, snapshot) -> Selection.

The Brain orchestrates classification, filtering, fast-path lookup,
feature extraction, scoring, exploration, and selection. It is pure
given a snapshot: same inputs in, same selection out (modulo bandit RNG,
which is seeded per-request optionally for determinism).
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, replace

from brain.bandit import BanditSampler
from brain.fastpath import FastPathCache, FastPathKey, context_bucket_for
from brain.scoring.features import FeatureContext, IQNormalizer
from brain.scoring.scorer import Scorer
from brain.selector import Selection, select_diverse
from brain.sessions import SessionTracker
from brain.workloads import WorkloadClassifier
from kernel.clock import now_mono
from kernel.errors import ClassifiedError, ErrorClass
from kernel.identity import ModelName, RouteKey
from kernel.types import (
    CanonicalRequest,
    Capability,
    RouteSnapshot,
    WorkloadClass,
)
from ops.settings import RoutingSettings, WorkloadSettings
from state.protocols import Snapshot
from state.tenants import TenantPolicy

__all__ = ["Brain", "NoViableRoute", "RoutingDecision", "is_explicit_pin"]


log = logging.getLogger(__name__)


_AUTO_MODEL_ALIASES = frozenset({"auto", "gateway-auto", "", None})


def is_explicit_pin(request: CanonicalRequest) -> bool:
    """True when the caller named a specific provider+model and therefore
    wants that exact route attempted directly, bypassing router scoring.
    Shared with orchestration.lifecycle so availability-based pruning
    doesn't strip the pinned route out from under the fast path below."""
    return (
        request.requested_provider is not None
        and request.requested_model is not None
        and str(request.requested_model).lower() not in _AUTO_MODEL_ALIASES
    )


def _availability_band(provider_availability: dict[str, float]) -> int:
    """Coarse availability band for fast-path keying.

    0 = all providers dead, 1 = some alive, 2 = all alive.
    """
    if not provider_availability:
        return 0
    alive = sum(1 for v in provider_availability.values() if v > 0.0)
    total = len(provider_availability)
    if alive == 0:
        return 0
    if alive == total:
        return 2
    return 1


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    selection: Selection
    workload: WorkloadClass
    estimated_input_tokens: int
    fast_path_hit: bool
    explored: bool


class NoViableRoute(ClassifiedError):
    """Raised when no route passes filters."""


class Brain:
    def __init__(
        self,
        *,
        scorer: Scorer,
        bandit: BanditSampler,
        sessions: SessionTracker,
        fast_path: FastPathCache,
        routing: RoutingSettings,
        classifier: WorkloadClassifier | None = None,
    ) -> None:
        self._scorer = scorer
        self._bandit = bandit
        self._sessions = sessions
        self._fast_path = fast_path
        self._cfg = routing
        self._context_safety_factor = routing.context_safety_factor
        self._classifier = classifier or WorkloadClassifier()
        self._iq_normalizer_cache: dict[tuple[int, WorkloadClass], IQNormalizer] = {}

    @classmethod
    def from_settings(
        cls,
        routing: RoutingSettings,
        workloads: WorkloadSettings,
        *,
        seed: int | None = None,
    ) -> "Brain":
        scorer = Scorer(
            {
                WorkloadClass.CHAT: workloads.chat,
                WorkloadClass.CODE: workloads.code,
                WorkloadClass.EXTRACT: workloads.extract,
                WorkloadClass.ESSAY: workloads.essay,
                WorkloadClass.AGENT: workloads.agent,
                WorkloadClass.BULK: workloads.bulk,
                WorkloadClass.PROBE: workloads.probe,
            }
        )
        rng = random.Random(seed) if seed is not None else random.Random()
        bandit = BanditSampler(exploration_rate=routing.exploration_rate, rng=rng)
        return cls(
            scorer=scorer,
            bandit=bandit,
            sessions=SessionTracker(),
            fast_path=FastPathCache(capacity=routing.fast_path_size),
            routing=routing,
        )

    # ----- Public API ----------------------------------------------------

    def select(
        self,
        request: CanonicalRequest,
        snapshot: Snapshot,
        *,
        provider_availability: dict[str, float],
        prompt_cache_hits: frozenset[str] = frozenset(),
        tenant_policy: TenantPolicy | None = None,
    ) -> RoutingDecision:
        workload = self._classifier.classify(request)
        est_tokens = request.estimated_input_tokens or 0
        cap_req = request.capability_requirement or Capability.NONE

        # ---------------------------------------------------------
        # DIRECT MODEL FAST-PATH
        # Bypass strict workload/IQ filtering for explicitly
        # requested models. Pass directly to scoring.
        # ---------------------------------------------------------
        explicit_model = is_explicit_pin(request)
        if explicit_model and request.requested_provider is not None:
            target_snap = next(
                (
                    s
                    for s in snapshot.routes
                    if s.route.provider == request.requested_provider
                    and self._model_matches(s.route.model, request.requested_model)
                ),
                None,
            )
            if target_snap:
                ctx = self._build_context(
                    workload, request, snapshot, provider_availability, prompt_cache_hits
                )
                scored = self._scorer.score_all([target_snap], ctx)
                sel = Selection(candidates=tuple(scored), state_version=snapshot.state_version)
                return RoutingDecision(
                    selection=sel,
                    workload=workload,
                    estimated_input_tokens=est_tokens,
                    fast_path_hit=True,
                    explored=False,
                )

        fp_key = FastPathKey(
            tenant=request.tenant,
            workload=workload,
            capability_signature=int(cap_req.value),
            context_bucket=context_bucket_for(est_tokens),
            requested_model=request.requested_model,
            requested_provider=request.requested_provider,
            availability_band=_availability_band(provider_availability),
        )
        if request.bypass_fast_path:
            cached_keys = None
        else:
            cached_keys = self._fast_path.get(fp_key, snapshot.state_version)
        if not request.bypass_fast_path and cached_keys is not None:
            snaps_by_key = {s.route.key: s for s in snapshot.routes}
            if set(cached_keys).issubset(snaps_by_key):
                cached_snaps = [snaps_by_key[k] for k in cached_keys]
                if cached_snaps:
                    ctx = self._build_context(
                        workload,
                        request,
                        snapshot,
                        provider_availability,
                        prompt_cache_hits,
                    )
                    scored = self._scorer.score_all(cached_snaps, ctx)
                    pin = self._resolve_pin(request, workload)
                    sel = select_diverse(
                        scored,
                        k=self._cfg.pool_size,
                        pin=pin,
                        state_version=snapshot.state_version,
                    )
                    return RoutingDecision(
                        selection=sel,
                        workload=workload,
                        estimated_input_tokens=est_tokens,
                        fast_path_hit=True,
                        explored=False,
                    )

        # Slow path: full filter + score + select.
        viable = self._filter(request, snapshot, workload, cap_req, est_tokens, tenant_policy)
        if not viable:
            log.warning(
                "[%s] NO VIABLE ROUTE  workload=%s  model=%r  provider=%r  caps=%s  est_tokens=%d  total_routes=%d",
                request.id,
                workload.value,
                request.requested_model,
                request.requested_provider,
                cap_req,
                est_tokens,
                len(snapshot.routes),
            )
            raise NoViableRoute(
                cls=ErrorClass.UNKNOWN,
                message=f"no viable route for workload={workload.value}",
            )

        ctx = self._build_context(
            workload, request, snapshot, provider_availability, prompt_cache_hits
        )
        scored = self._scorer.score_all(viable, ctx)
        scored.sort(key=lambda c: -c.score)

        deterministic_top = scored[0].snapshot.route.key

        overrides = self._bandit.sample(viable, deterministic_top, workload, now=now_mono())

        if overrides:
            # Re-score with exploration overrides injected into context.
            ctx = replace(ctx, exploration_overrides=dict(overrides))
            scored = self._scorer.score_all(viable, ctx)
            override_key = RouteKey(next(iter(overrides)))
            override_candidate = next(c for c in scored if c.snapshot.route.key == override_key)
            scored = [override_candidate] + [
                c for c in scored if c.snapshot.route.key != override_key
            ]
            scored.sort(key=lambda c: -c.score)

        pin = self._resolve_pin(request, workload)
        sel = select_diverse(
            scored,
            k=self._cfg.pool_size,
            pin=pin,
            state_version=snapshot.state_version,
        )
        self._fast_path.put(fp_key, sel)

        return RoutingDecision(
            selection=sel,
            workload=workload,
            estimated_input_tokens=est_tokens,
            fast_path_hit=False,
            explored=bool(overrides),
        )

    def _log_reject(self, req_id, route_key: str, reason: str) -> None:
        log.debug("[%s]   REJECT %s — %s", req_id, route_key, reason)

    def record_outcome_for_session(
        self,
        request: CanonicalRequest,
        route: RouteKey,
        workload: WorkloadClass,
        *,
        succeeded: bool,
        error: ErrorClass | None,
    ) -> None:
        """Called by orchestration after every served request."""
        if succeeded:
            self._sessions.record_success(request.session, route, workload)
        else:
            cap_mismatch = error is not None and error.is_capability_mismatch
            self._sessions.record_failure(
                request.session, route, workload, capability_mismatch=cap_mismatch
            )

    # ----- Internals -----------------------------------------------------

    def _filter(
        self,
        request: CanonicalRequest,
        snapshot: Snapshot,
        workload: WorkloadClass,
        cap_req: Capability,
        est_tokens: int,
        tenant_policy: TenantPolicy | None,
    ) -> list[RouteSnapshot]:
        out: list[RouteSnapshot] = []
        needed_ctx = int(est_tokens * self._context_safety_factor)
        req_provider = request.requested_provider
        req_model = request.requested_model
        explicit_model = req_model is not None and str(req_model).lower() not in _AUTO_MODEL_ALIASES

        # Pre-filter by provider if one is explicitly requested. This avoids
        # iterating the entire route pool when the caller pins a provider.
        route_pool = snapshot.routes
        if req_provider is not None:
            route_pool = tuple(s for s in snapshot.routes if s.route.provider == req_provider)
            if not route_pool:
                log.info(
                    "[%s] FILTER: no routes for provider=%s",
                    request.id,
                    req_provider,
                )
                return []

        log.debug(
            "[%s] FILTER START  total=%d  model=%r  provider=%r  caps=%s  needed_ctx=%d",
            request.id,
            len(snapshot.routes),
            req_model,
            req_provider,
            cap_req,
            needed_ctx,
        )

        for s in route_pool:
            r = s.route
            if not r.enabled:
                self._log_reject(request.id, r.key, "disabled")
                continue
            if tenant_policy is not None:
                if (
                    tenant_policy.blocked_providers
                    and r.provider in tenant_policy.blocked_providers
                ):
                    self._log_reject(request.id, r.key, f"tenant blocked provider={r.provider}")
                    continue
                if (
                    tenant_policy.allowed_providers is not None
                    and r.provider not in tenant_policy.allowed_providers
                ):
                    self._log_reject(request.id, r.key, f"tenant provider not allowed={r.provider}")
                    continue
                if workload not in tenant_policy.allowed_workloads:
                    self._log_reject(
                        request.id, r.key, f"tenant workload not allowed={workload.value}"
                    )
                    continue
                if r.iq_curated < tenant_policy.min_iq:
                    self._log_reject(
                        request.id, r.key, f"iq={r.iq_curated} < min_iq={tenant_policy.min_iq}"
                    )
                    continue
            if not r.supports(cap_req):
                self._log_reject(
                    request.id, r.key, f"capability mismatch has={r.capabilities} need={cap_req}"
                )
                continue
            if r.honest_context < needed_ctx:
                self._log_reject(
                    request.id, r.key, f"context {r.honest_context} < needed {needed_ctx}"
                )
                continue
            if s.state.circuit.state == "open":
                self._log_reject(request.id, r.key, "circuit OPEN")
                continue
            if explicit_model:
                assert req_model is not None
                if self._model_matches(r.model, req_model) is False:
                    self._log_reject(
                        request.id, r.key, f"model mismatch route={r.model} req={req_model}"
                    )
                    continue
            out.append(s)

        log.info(
            "[%s] FILTER DONE  viable=%d/%d  [%s]",
            request.id,
            len(out),
            len(snapshot.routes),
            ", ".join(s.route.key for s in out[:8]) or "none",
        )
        return out

    @staticmethod
    def _model_matches(route_model: ModelName, requested: ModelName) -> bool:
        r = str(route_model).lower()
        q = str(requested).lower()
        return r == q or r.endswith("/" + q) or q.endswith("/" + r)

    def _build_context(
        self,
        workload: WorkloadClass,
        request: CanonicalRequest,
        snapshot: Snapshot,
        provider_availability: dict[str, float],
        prompt_cache_hits: frozenset[str],
    ) -> FeatureContext:
        est_in = request.estimated_input_tokens or 0
        est_out = min(request.sampling.max_tokens, max(256, est_in // 4))
        weights = self._scorer.weights_by_workload.get(workload)
        freshness_grace = weights.freshness_grace_s if weights else 60.0
        freshness_decay = weights.freshness_decay_s if weights else 840.0
        return FeatureContext(
            workload=workload,
            estimated_input_tokens=est_in,
            estimated_output_tokens=est_out,
            provider_availability=provider_availability,
            prompt_cache_hits=prompt_cache_hits,
            session_recent_successes=self._sessions.recent_successes(request.session),
            now=now_mono(),
            iq_normalizer=self._get_iq_normalizer(snapshot, workload),
            freshness_grace_s=freshness_grace,
            freshness_decay_s=freshness_decay,
        )

    def _get_iq_normalizer(
        self,
        snapshot: Snapshot,
        workload: WorkloadClass,
    ) -> IQNormalizer:
        cache_key = (snapshot.state_version, workload)
        cached = self._iq_normalizer_cache.get(cache_key)
        if cached is not None:
            return cached
        normalizer = IQNormalizer(list(snapshot.routes), workload)
        self._iq_normalizer_cache[cache_key] = normalizer
        # Evict stale entries (keep cache bounded)
        if len(self._iq_normalizer_cache) > 64:
            current = snapshot.state_version
            stale = [k for k in self._iq_normalizer_cache if k[0] < current - 100]
            for k in stale:
                del self._iq_normalizer_cache[k]
        return normalizer

    def _resolve_pin(self, request: CanonicalRequest, workload: WorkloadClass) -> RouteKey | None:
        return self._sessions.pin_for(request.session, workload)
