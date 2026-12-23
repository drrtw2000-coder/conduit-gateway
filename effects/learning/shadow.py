"""
Shadow traffic -- mirrors a configurable ratio of eligible production
traffic to uncertain candidate routes, then evaluates via the Judge
on the background loop.

Key design:
- The serving path calls ``observe_primary()`` which returns immediately.
- Actual shadow execution runs on background loop via ``submit()``.
- Shadow emits ``EvalOutcome``, not production ``Outcome``.
- Pairwise compare emits both primary and shadow IQ updates.

Billing isolation
-----------------
The shadow request runs under a synthetic ``SHADOW_TENANT`` rather
than the original requester's tenant. The shadow invocation
consumes tokens from the gateway's pool and is charged to the
shadow tenant's (generous) policy, not the user's daily budget.
The user has no idea their request was mirrored and pays nothing
extra for the reliability experiment.

This is implemented by overwriting ``shadow_request.tenant`` before
calling ``lifecycle.serve(shadow_request)``. The shadow request
travels through the normal lifecycle, the budget service acquires
a lease against the shadow tenant's keys, and the ``StateBus.emit``
for the shadow's ``Outcome`` (if any) records usage against the
shadow tenant. The user-facing ``Outcome`` is never emitted for
the shadow; only ``EvalOutcome`` events (which the projector's
``apply_eval`` consumes for IQ learning without touching tenant
billing).
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol, Sequence

from effects.learning.judge import CompareResult
from kernel.clock import deadline_in, duration, now_mono
from kernel.identity import RequestId, RouteKey, TenantId, parse_route_key
from kernel.types import (
    CanonicalRequest,
    Capability,
    EvalOutcome,
    NormalizedResponse,
    WorkloadClass,
)

if TYPE_CHECKING:
    from ops.background import BackgroundLoop
    from state.wire import StateLayer

__all__ = ["ShadowMirror"]


# ---------------------------------------------------------------------------
# Synthetic shadow tenant
# ---------------------------------------------------------------------------
# All shadow traffic is billed to this synthetic tenant. The tenant
# registry must register a policy for this id with generous limits
# (no daily cost cap, no per-request cap) so shadow traffic isn't
# rate-limited or budget-exhausted.
SHADOW_TENANT: TenantId = TenantId("shadow")


class _Lifecycle(Protocol):
    async def serve(self, request: CanonicalRequest) -> object: ...


class _Judge(Protocol):
    async def compare(
        self,
        *,
        prompt: str,
        primary_response: str,
        shadow_response: str,
        workload: WorkloadClass,
    ) -> CompareResult: ...


log = logging.getLogger(__name__)

_ELIGIBLE_WORKLOADS = frozenset({WorkloadClass.CHAT, WorkloadClass.EXTRACT})


@dataclass(frozen=True, slots=True)
class _ShadowCandidate:
    route: RouteKey
    beta_variance: float
    evidence_count: int


class ShadowMirror:
    """Mirrors production requests to uncertain routes for evaluation."""

    def __init__(
        self,
        lifecycle: _Lifecycle,
        state: "StateLayer",
        judge: _Judge,
        background: "BackgroundLoop",
        mirror_ratio: float = 0.01,
        min_uncertainty: int = 10,
    ) -> None:
        self._lifecycle = lifecycle
        self._state = state
        self._judge = judge
        self._background = background
        self._mirror_ratio = mirror_ratio
        self._min_uncertainty = min_uncertainty

    def observe_primary(
        self,
        request: CanonicalRequest,
        response: NormalizedResponse,
        selection: object,
    ) -> None:
        """Called after a successful production execution. Must not block."""
        if not self._eligible(request, response, selection):
            return

        primary_route = response.served_route
        candidates = self._select_candidates(primary_route, request)
        if not candidates:
            return

        if random.random() >= self._mirror_ratio:
            return

        target = random.choice(candidates)
        self._background.submit(
            self._run_shadow(request, response, target.route),
            name=f"shadow-{request.id}-{target.route}",
        )

    def _eligible(
        self,
        request: CanonicalRequest,
        response: NormalizedResponse,
        selection: object,
    ) -> bool:
        if request.stream:
            return False
        if request.workload not in _ELIGIBLE_WORKLOADS:
            return False
        if request.workload == WorkloadClass.PROBE:
            return False
        return bool(response.content.text_only().strip())

    def _select_candidates(
        self,
        primary_route: RouteKey,
        request: CanonicalRequest,
    ) -> Sequence[_ShadowCandidate]:
        """Select uncertain candidate routes excluding the primary."""
        snapshot = self._state.bus.snapshot()
        cap_req = request.capability_requirement

        candidates: list[_ShadowCandidate] = []
        for sr in snapshot.routes:
            route = sr.route
            if route.key == primary_route:
                continue
            if not route.enabled:
                continue
            if sr.state.circuit.state == "open":
                continue
            if cap_req and not route.supports(cap_req):
                continue

            posterior = sr.state.success_posterior
            alpha = posterior.alpha
            beta = posterior.beta
            evidence = alpha + beta - 6
            if evidence > self._min_uncertainty:
                continue

            n = alpha + beta
            variance = (alpha * beta) / ((n**2) * (n + 1)) if n > 0 else 0.5
            candidates.append(
                _ShadowCandidate(
                    route=route.key,
                    beta_variance=variance,
                    evidence_count=int(evidence),
                )
            )

        candidates.sort(key=lambda c: c.beta_variance, reverse=True)
        return candidates[:3]

    async def _run_shadow(
        self,
        primary_request: CanonicalRequest,
        primary_response: NormalizedResponse,
        target_route: RouteKey,
    ) -> None:
        """
        Execute the shadow request and evaluate via judge.

        The shadow request's ``tenant`` is overwritten with
        ``SHADOW_TENANT`` before serving. This is the critical fix
        for finding #30: the original requester must not be billed
        for the mirrored request. The shadow tenant is registered
        with a generous policy so shadow traffic isn't rate-limited
        or budget-exhausted.

        Only ``EvalOutcome`` is emitted (not production ``Outcome``).
        The ``EvalOutcome``'s ``tenant`` field is set to
        ``SHADOW_TENANT`` for consistency, though the bus's
        ``emit_eval`` path doesn't touch tenant billing regardless
        of the tenant value (evals are for IQ learning, not
        billing).
        """
        shadow_id = RequestId(f"{primary_request.id}-shadow")
        now = now_mono()
        try:
            requested_provider, requested_model = parse_route_key(target_route)
        except ValueError:
            log.exception("Invalid shadow target route: %s", target_route)
            return

        shadow_request = replace(
            primary_request,
            id=shadow_id,
            received_at=now,
            deadline=deadline_in(duration(60.0)),
            requested_model=requested_model,
            requested_provider=requested_provider,
            capability_requirement=primary_request.capability_requirement or Capability.NONE,
            bypass_cache=True,
            bypass_fast_path=True,
            # CRITICAL: bill the shadow to a synthetic tenant, not
            # the original requester. The shadow tenant is
            # registered in the tenant registry with generous
            # limits. The user has no idea their request was
            # mirrored and pays nothing extra for the reliability
            # experiment.
            tenant=SHADOW_TENANT,
            # The session id is preserved for cache-scope grouping
            # but a unique session would prevent cross-shadow
            # contamination. Keep the original session so the
            # shadow's cache behaviour mirrors the primary's.
        )

        workload = primary_request.workload or WorkloadClass.CHAT
        prompt_text = (
            primary_request.messages[0].content.text_only() if primary_request.messages else ""
        )

        try:
            # T5-A: marshal the serve() call back to the serving loop so the
            # budget lease / FairSemaphore run there.
            if self._background is not None:
                result = await self._background.run_on_serving_loop(
                    self._lifecycle.serve(shadow_request)
                )
            else:
                result = await self._lifecycle.serve(shadow_request)
            shadow_text = result.response.content.text_only()

            compare = await self._judge.compare(
                prompt=prompt_text,
                primary_response=primary_response.content.text_only(),
                shadow_response=shadow_text,
                workload=workload,
            )

            judge_cost_half = compare.cost_usd / 2.0
            at = now_mono()

            # Emit eval outcome for primary route. The tenant is
            # ``SHADOW_TENANT`` for consistency (the eval bus path
            # doesn't bill, but downstream consumers may log the
            # tenant for debugging).
            primary_eval = EvalOutcome(
                request_id=shadow_id,
                tenant=SHADOW_TENANT,
                route=primary_response.served_route,
                workload=workload,
                score=compare.primary_score,
                dimensions={"shadow_compare": compare.primary_score},
                judge_route=compare.judge_route,
                cost_usd=judge_cost_half,
                source="shadow",
                at=at,
            )
            self._state.bus.emit_eval(primary_eval)

            # Emit eval outcome for shadow route.
            shadow_eval = EvalOutcome(
                request_id=shadow_id,
                tenant=SHADOW_TENANT,
                route=result.response.served_route,
                workload=workload,
                score=compare.shadow_score,
                dimensions={"shadow_compare": compare.shadow_score},
                judge_route=compare.judge_route,
                cost_usd=judge_cost_half,
                source="shadow",
                at=at,
            )
            self._state.bus.emit_eval(shadow_eval)

        except Exception:
            log.exception("Shadow execution failed for route %s", target_route)
            at = now_mono()
            failed_eval = EvalOutcome(
                request_id=shadow_id,
                tenant=SHADOW_TENANT,
                route=target_route,
                workload=workload,
                score=0.0,
                dimensions={"serve_error": 1.0},
                judge_route=RouteKey("judge"),
                cost_usd=0.0,
                source="shadow",
                at=at,
            )
            self._state.bus.emit_eval(failed_eval)
