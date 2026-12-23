"""
The Executor.

Strategy selection given a ``Selection`` from the Brain:

- **Solo**: single candidate, no hedge. Used when the candidate is fast
  and confident, or when the budget is too thin for hedging.
- **Hedged**: primary + one cross-provider hedge target chosen for
  fastest-likely completion. Both arms are launched; whichever
  finishes first wins. The loser is cancelled and explicitly reaped
  so its budget report fires.
- **Cascading**: sequential attempts with adaptive timeouts. Used when
  the request requires heterogeneous degradation (different
  strategies per candidate).

The executor calls into ``BudgetService.lease()``, ``Adapter.call()``,
and the ``StreamMultiplexer``. It produces a ``NormalizedResponse``
plus a tuple of ``ServedAttempt`` records.

Cancellation discipline
-----------------------
Every streaming path wraps its consumer in ``contextlib.aclosing`` so
the inner ``stream_mux.wrap`` generator's ``finally`` (budget report)
runs even if the consumer is cancelled mid-iteration. The lease
release is handled by the ``async with budgets.lease(...)`` inside
the generator returned by ``_open_stream``; the outer consumer's
``aclosing`` triggers the generator's ``__aexit__`` chain.

The sync paths use ``try/except/else/finally`` with explicit
``budgets.report(...)`` calls so accounting is always updated, even
on ``ClassifiedError``.

Streaming tool capture
----------------------
The ``StreamMultiplexer`` owns the tool-call delta accumulator (it
is the only place that sees every delta in order). The mux exposes
``finalize_tools()`` which the executor's stream ``_iter``
generators call in a ``finally`` block after the stream completes.
The returned ``ToolUsePart`` objects are appended to
``finalizer._tool_uses`` so the lifecycle can build a complete
``NormalizedResponse`` with both text and tool calls.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import aclosing, suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, AsyncIterator, Final

from prometheus_client import Counter

from brain.selector import Selection
from effects.adapters.protocol import Credentials, ProviderAdapter, ProviderRequest
from kernel.clock import (
    Duration,
    Monotonic,
    as_seconds,
    duration,
    now_mono,
    now_wall,
    remaining,
)
from kernel.concurrency import BoundedAsyncQueue, OverflowPolicy, QueueClosed
from kernel.errors import ClassifiedError, ErrorClass
from kernel.identity import RouteKey
from kernel.telemetry import UpstreamTelemetry
from kernel.types import (
    CanonicalRequest,
    Content,
    NormalizedChunk,
    NormalizedResponse,
    TextPart,
    ToolUsePart,
    WorkloadClass,
)
from orchestration.degradation.pipeline import DegradationPipeline, DegradationPlan
from orchestration.hedge import (
    open_stream_with_first_chunk,
    race_hedge,
    race_stream_first_chunk,
)
from orchestration.results import ServedAttempt

if TYPE_CHECKING:
    from effects.adapters.registry import AdapterRegistry
    from orchestration.stream_mux import StreamMultiplexer
    from state.wire import StateLayer


__all__ = ["Executor", "StreamFinalizer"]


log = logging.getLogger(__name__)

# P8/H1: observable enforcement of the hedge cost cap. A plain module-level
# prometheus counter (the MetricsRegistry on app.state is not reachable from
# the Executor without threading it through the state layer).
HEDGE_SKIPPED = Counter(
    "gateway_hedge_skipped_total",
    "Hedged strategy downgraded to solo by cost/workload policy",
    ["provider", "reason"],
)


# Heuristic used when the provider does not report completion_tokens but the
# call produced reasoning content, tool-call argument JSON, or visible content.
# Empirically tuned for English text + tool JSON; biases high (ceiling) so we
# never under-bill a tenant. When the provider DOES report usage, we trust it
# exactly (no double-estimate) -- see _call_and_collect.
_ESTIMATED_CHARS_PER_TOKEN: Final[int] = 4


# ---------------------------------------------------------------------------
# StreamFinalizer
# ---------------------------------------------------------------------------
@dataclass
class StreamFinalizer:
    """
    Holds the running attempt records and finalization data for a stream.

    The finalizer is updated by the stream consumer as chunks arrive
    (token counts, finish reason). When the stream completes, the
    caller calls ``build_response(text)`` to assemble the
    ``NormalizedResponse`` for downstream consumers.

    Tool calls captured by the mux's ``_ToolAcc`` are pulled via
    ``capture_tools_from(mux)`` in the executor's ``_iter`` finally
    block. The mux is the only place that sees every tool delta in
    order, so the executor must defer to it for tool reconstruction.
    """

    _attempts: list[ServedAttempt]
    _route: RouteKey
    _started_at: Monotonic
    _prompt_tokens: int = 0
    _completion_tokens: int = 0
    _cost_usd: float = 0.0
    _tool_uses: list[ToolUsePart] = field(default_factory=list)
    _finish_reason: str = "stop"

    def attempts(self) -> tuple[ServedAttempt, ...]:
        return tuple(self._attempts)

    def capture_tools_from(self, mux: "StreamMultiplexer") -> None:
        """
        Pull the accumulated tool calls from the mux.

        Called in the ``finally`` block of the executor's stream
        ``_iter`` generators. The mux's ``finalize_tools()`` returns
        the tool calls in first-appearance order. The finalizer
        appends them to ``_tool_uses`` so ``build_response`` includes
        them in the final ``NormalizedResponse``.

        Safe to call multiple times (each call returns the same
        tools; we only extend if the list is empty to avoid
        duplication on retry paths).
        """
        if self._tool_uses:
            return
        tools = mux.finalize_tools()
        if tools:
            self._tool_uses.extend(tools)

    def build_response(self, content_text: str) -> NormalizedResponse:
        parts: list[TextPart | ToolUsePart] = []
        if content_text:
            parts.append(TextPart(text=content_text))
        parts.extend(self._tool_uses)
        return NormalizedResponse(
            content=Content(parts=tuple(parts)),
            finish_reason=self._finish_reason,  # type: ignore[arg-type]
            prompt_tokens=self._prompt_tokens,
            completion_tokens=self._completion_tokens,
            served_route=self._route,
            served_at=now_wall(),
            latency_s=float(now_mono()) - float(self._started_at),
            cost_usd=self._cost_usd,
        )


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------
class Executor:
    def __init__(
        self,
        *,
        adapters: "AdapterRegistry",
        state: "StateLayer",
        degradation: DegradationPipeline,
        stream_mux_factory,
        hedge_enabled: bool = True,
        ttft_multiplier: float = 2.0,
        ttft_max_s: float = 5.0,
        stream_buffer_size: int = 16,
        max_hedge_cost_usd: float = 0.002,
        hedge_blocked_workloads: frozenset[str] = frozenset({"bulk"}),
    ) -> None:
        self._adapters = adapters
        self._state = state
        self._degradation = degradation
        self._stream_mux_factory = stream_mux_factory
        self._hedge_enabled = hedge_enabled
        self._ttft_multiplier = ttft_multiplier
        self._ttft_max_s = ttft_max_s
        self._stream_buffer_size = stream_buffer_size
        # P8/H1: hedging doubles upstream spend per request; the loser's
        # cost is absorbed by the gateway. Cap the strategy by the primary
        # route's estimated cost and by workload class so expensive or
        # bulk-correlated requests run solo. 0.0 disables the cost cap.
        self._max_hedge_cost_usd = max_hedge_cost_usd
        self._hedge_blocked_workloads = hedge_blocked_workloads

    # ----- Sync entrypoint ----------------------------------------------

    async def execute_sync(
        self,
        *,
        request: CanonicalRequest,
        selection: Selection,
        workload: WorkloadClass,
    ) -> tuple[NormalizedResponse, list[ServedAttempt]]:
        if not selection.candidates:
            raise ClassifiedError(ErrorClass.UNKNOWN, "no candidates")

        plans = self._degradation.plans_for(request, selection)
        strategy = self._pick_strategy(request, selection, plans, workload=workload)
        log.info(
            "[%s] strategy=%s candidates=%d",
            request.id,
            strategy,
            len(selection.candidates),
        )

        if strategy == "cascade":
            return await self._execute_cascade(request, selection, plans)
        if strategy == "solo" or not self._hedge_enabled:
            return await self._execute_solo(request, selection, plans)
        return await self._execute_hedged(request, selection, plans)

    # ----- Stream entrypoint --------------------------------------------

    async def execute_stream(
        self,
        *,
        request: CanonicalRequest,
        selection: Selection,
        workload: WorkloadClass,
    ) -> tuple[AsyncIterator[NormalizedChunk], StreamFinalizer]:
        if not selection.candidates:
            raise ClassifiedError(ErrorClass.UNKNOWN, "no candidates")

        plans = self._degradation.plans_for(request, selection)
        strategy = self._pick_strategy(request, selection, plans, workload=workload)

        if strategy == "cascade":
            return await self._stream_cascade(request, selection, plans)
        if strategy == "solo" or not self._hedge_enabled:
            return await self._stream_solo(request, selection, plans)
        return await self._stream_hedged(request, selection, plans)

    # ----- Strategy selection -------------------------------------------

    _NOMINAL_OUTPUT_TOKENS: Final[int] = 1024

    def _pick_strategy(
        self,
        request: CanonicalRequest,
        selection: Selection,
        plans: dict[RouteKey, DegradationPlan],
        *,
        workload: WorkloadClass | None = None,
    ) -> str:
        # Heterogeneous strategies need ordered attempts.
        plan_kinds = {plans[c.snapshot.route.key].kind for c in selection.candidates}
        if len(plan_kinds) > 1 or "prompted_tool" in plan_kinds:
            return "cascade"
        if len(selection.candidates) == 1:
            return "solo"
        # Same-provider candidates: hedging is wasted (correlated failure).
        primary_prov = selection.candidates[0].snapshot.route.provider
        if all(c.snapshot.route.provider == primary_prov for c in selection.candidates):
            return "solo"
        # P8/H1: workload-based block (bulk traffic gains nothing from a race
        # — the arms fail together under the same rate limits).
        if workload is not None and workload.value in self._hedge_blocked_workloads:
            self._record_hedge_skip(selection, "blocked_workload")
            return "solo"
        # P8/H1: absolute cost ceiling on the primary candidate. Hedging
        # launches two full upstream calls; if the primary alone is already
        # past the cap, racing a second arm doubles an expensive spend.
        if self._max_hedge_cost_usd > 0.0:
            route = selection.candidates[0].snapshot.route
            est_cost = route.cost.estimate(
                request.estimated_input_tokens or 0, self._NOMINAL_OUTPUT_TOKENS
            )
            if est_cost > self._max_hedge_cost_usd:
                self._record_hedge_skip(selection, "cost_cap")
                return "solo"
        return "hedged"

    def _record_hedge_skip(self, selection: Selection, reason: str) -> None:
        route = selection.candidates[0].snapshot.route
        HEDGE_SKIPPED.labels(provider=str(route.provider), reason=reason).inc()
        log.info(
            "hedge skipped: provider=%s reason=%s candidates=%d",
            route.provider,
            reason,
            len(selection.candidates),
        )

    # ----- Solo execution -----------------------------------------------

    async def _execute_solo(
        self,
        request: CanonicalRequest,
        selection: Selection,
        plans: dict[RouteKey, DegradationPlan],
    ) -> tuple[NormalizedResponse, list[ServedAttempt]]:
        attempts: list[ServedAttempt] = []
        last_error: ClassifiedError | None = None
        for candidate in selection.candidates:
            plan = plans[candidate.snapshot.route.key]
            t0 = now_mono()
            try:
                response = await self._run_single_sync(
                    request,
                    candidate.snapshot.route,
                    plan,
                    role="solo",
                )
                attempts.append(
                    _attempt_success(
                        route=candidate.snapshot.route.key,
                        role="solo",
                        started_at=t0,
                        response=response,
                    )
                )
                return response, attempts
            except ClassifiedError as exc:
                last_error = exc
                attempts.append(
                    _attempt_failure(
                        route=candidate.snapshot.route.key,
                        role="solo",
                        started_at=t0,
                        error=exc.cls,
                    )
                )
                log.info(
                    "[%s] solo attempt %s failed: %s",
                    request.id,
                    candidate.snapshot.route.key,
                    exc.cls.value,
                )
                if not self._should_continue(exc.cls):
                    break
        raise last_error or ClassifiedError(ErrorClass.UNKNOWN, "no candidate succeeded")

    async def _run_single_sync(
        self,
        request: CanonicalRequest,
        route,
        plan: DegradationPlan,
        *,
        role: str,
    ) -> NormalizedResponse:
        adapter = self._get_adapter(route)  # 2.3: classified, before any probe claim

        probe_token: Monotonic | None = None
        circuit_status = self._state.circuits.status(route.key)
        if not request.is_arena and circuit_status.state.value == "half_open":
            probe_token = now_mono()
            if not self._state.circuits.probe_attempt(route.key, probe_token):
                raise ClassifiedError(
                    ErrorClass.RATE_LIMITED,
                    f"route {route.key} is half-open; probe limit reached",
                )
        adjusted_request = plan.pre_request(request)
        provider_req = ProviderRequest(
            canonical=adjusted_request,
            route=route,
            deadline=request.deadline,
            stream=False,
            telemetry_profile=self._state.registry.telemetry_profile(route.provider),
            rate_limit_group=self._state.registry.rate_limit_group(route.provider),
        )
        log.info(
            "[%s] EXEC %s  route=%s  adapter=%s  model=%s  plan=%s",
            request.id,
            role,
            route.key,
            route.adapter_name,
            route.model,
            plan.kind,
        )
        try:
            async with self._state.budgets.lease(
                route.provider, request.deadline, route.model
            ) as lease:
                response = await self._call_and_collect(adapter, provider_req, lease)
        except BaseException:
            # If lease acquisition failed BEFORE _call_and_collect's report() ran,
            # the half-open claim never cleared. Release it (token-guarded, and
            # state-guarded to avoid clobbering a later claimer after record_*).
            if (
                probe_token is not None
                and self._state.circuits.status(route.key).state.value == "half_open"
            ):
                self._state.circuits.release_probe(route.key, probe_token)
            raise
        return plan.post_response(response, adjusted_request)

    async def _call_and_collect(
        self,
        adapter: ProviderAdapter,
        provider_req: ProviderRequest,
        lease,
    ) -> NormalizedResponse:
        """
        Sync collection of a single adapter call.

        Reports to the budget on every exit path. The lease is
        already held by the caller (``_run_single_sync``).
        """
        creds = Credentials(api_key=lease.api_key, key_index=lease.key_index)
        content_text = ""
        reasoning_text = ""
        tool_uses: list[ToolUsePart] = []
        prompt_t = 0
        completion_t = 0
        finish_reason = "stop"
        t0 = now_mono()

        succeeded = False
        report_error: ErrorClass | None = None
        telemetry: UpstreamTelemetry | None = None

        # Capture retry_after and telemetry for the finally block
        retry_after_out = None
        telemetry_out = None

        try:
            async for chunk in adapter.call(provider_req, creds):
                if chunk.telemetry is not None:
                    telemetry = chunk.telemetry
                if chunk.content_delta:
                    content_text += chunk.content_delta
                if chunk.reasoning_delta:
                    reasoning_text += chunk.reasoning_delta
                if chunk.tool_use_deltas:
                    tool_uses.extend(chunk.tool_use_deltas)
                if chunk.prompt_tokens:
                    prompt_t = chunk.prompt_tokens
                if chunk.completion_tokens:
                    completion_t = chunk.completion_tokens
                if chunk.finish_reason:
                    finish_reason = chunk.finish_reason
        except ClassifiedError as exc:
            report_error = exc.cls
            retry_after_out = exc.retry_after
            telemetry_out = exc.telemetry
            log.warning(
                "[%s] ADAPTER ERROR  route=%s  error=%s  msg=%s",
                provider_req.canonical.id,
                provider_req.route.key,
                exc.cls.value,
                str(exc)[:200],
            )
            raise
        except Exception as exc:
            report_error = ErrorClass.UNKNOWN
            retry_after_out = None
            telemetry_out = None
            log.exception(
                "[%s] ADAPTER UNEXPECTED  route=%s  error=%s",
                provider_req.canonical.id,
                provider_req.route.key,
                exc,
            )
            raise ClassifiedError(ErrorClass.UNKNOWN, str(exc)) from exc
        else:
            succeeded = bool(content_text or tool_uses)
            report_error = None if succeeded else ErrorClass.EMPTY_RESPONSE
            retry_after_out = None
            telemetry_out = telemetry

            # Provider did not report usage but produced billable output.
            # Estimate ceiling tokens from reasoning + tool-arg JSON + content.
            # We never double-estimate: when the provider reports, the reported
            # value is trusted and this branch is skipped.
            if completion_t == 0 and (reasoning_text or tool_uses or content_text):
                est_chars = (
                    len(reasoning_text)
                    + sum(len(t.arguments or "") for t in tool_uses)
                    + len(content_text)
                )
                completion_t = max(1, -(-est_chars // _ESTIMATED_CHARS_PER_TOKEN))
                log.debug(
                    "provider_usage=absent est_tokens=%d chars=%d",
                    completion_t,
                    est_chars,
                )
        finally:
            if not provider_req.canonical.is_arena and (report_error is not None or succeeded):
                self._state.budgets.report(
                    lease,
                    route=provider_req.route.key,
                    succeeded=succeeded,
                    error=report_error,
                    retry_after=retry_after_out,
                    telemetry=telemetry_out,
                    prompt_tokens=prompt_t,
                    completion_tokens=completion_t,
                    at=now_mono(),
                    model=provider_req.route.model,
                )

        if not succeeded:
            log.warning(
                "[%s] EMPTY RESPONSE  route=%s  content_len=%d  tool_uses=%d",
                provider_req.canonical.id,
                provider_req.route.key,
                len(content_text),
                len(tool_uses),
            )
            raise ClassifiedError(ErrorClass.EMPTY_RESPONSE, "no content")

        log.info(
            "[%s] ADAPTER OK  route=%s  content_len=%d  prompt_t=%d  comp_t=%d  finish=%s",
            provider_req.canonical.id,
            provider_req.route.key,
            len(content_text),
            prompt_t,
            completion_t,
            finish_reason,
        )

        cost = provider_req.route.cost.estimate(prompt_t, completion_t)
        parts: tuple[TextPart | ToolUsePart, ...] = ()
        if content_text:
            parts = (TextPart(text=content_text), *tuple(tool_uses))
        else:
            parts = tuple(tool_uses)
        return NormalizedResponse(
            content=Content(parts=parts),
            finish_reason=finish_reason,  # type: ignore[arg-type]
            prompt_tokens=prompt_t,
            completion_tokens=completion_t,
            served_route=provider_req.route.key,
            served_at=now_wall(),
            latency_s=float(now_mono()) - float(t0),
            cost_usd=cost,
            reasoning=reasoning_text,
        )

    # ----- Hedged execution ---------------------------------------------

    async def _execute_hedged(
        self,
        request: CanonicalRequest,
        selection: Selection,
        plans: dict[RouteKey, DegradationPlan],
    ) -> tuple[NormalizedResponse, list[ServedAttempt]]:
        primary = selection.candidates[0]
        hedge = self._pick_hedge_target(selection)
        if hedge is None:
            return await self._execute_solo(request, selection, plans)

        primary_plan = plans[primary.snapshot.route.key]
        hedge_plan = plans[hedge.snapshot.route.key]

        ttft_budget = self._compute_ttft(primary, request.deadline)
        attempts: list[ServedAttempt] = []

        async def _run(route, plan, role: str):
            t0 = now_mono()
            try:
                resp = await self._run_single_sync(request, route, plan, role=role)
                return ("ok", resp, t0)
            except ClassifiedError as exc:
                return ("fail", exc, t0)

        outcome = await race_hedge(
            primary_call=lambda: _run(primary.snapshot.route, primary_plan, "primary"),
            hedge_call=lambda: _run(hedge.snapshot.route, hedge_plan, "hedge"),
            ttft_budget=ttft_budget,
            deadline=request.deadline,
        )

        log.info(
            "[%s] hedge outcome: primary=%s hedge_launched=%s hedge=%s",
            request.id,
            outcome.primary_kind,
            outcome.hedge_launched,
            outcome.hedge_kind,
        )

        if outcome.primary_kind == "ok":
            response = outcome.primary_result
            attempts.append(
                _attempt_success(
                    route=primary.snapshot.route.key,
                    role="primary" if outcome.hedge_launched else "solo",
                    started_at=outcome.primary_started_at,
                    response=response,
                )
            )
            if outcome.hedge_launched:
                if outcome.hedge_kind == "ok":
                    attempts.append(
                        _attempt_success(
                            route=hedge.snapshot.route.key,
                            role="hedge",
                            started_at=outcome.hedge_started_at,
                            response=outcome.hedge_result,
                        )
                    )
                    self._cache_fill_loser(request, outcome.hedge_result, hedge)
                elif outcome.hedge_kind == "fail":
                    # Record actual hedge failures to update BetaPosterior
                    attempts.append(
                        _attempt_failure(
                            route=hedge.snapshot.route.key,
                            role="hedge",
                            started_at=outcome.hedge_started_at,
                            error=outcome.hedge_result.cls,
                        )
                    )
                # else: hedge_kind is None -> Cancelled because primary won.
                # DO NOT record as a failure. The route is healthy, just slower than primary.
            return response, attempts

        attempts.append(
            _attempt_failure(
                route=primary.snapshot.route.key,
                role="primary",
                started_at=outcome.primary_started_at,
                error=outcome.primary_result.cls,
            )
        )
        if outcome.hedge_kind == "ok":
            attempts.append(
                _attempt_success(
                    route=hedge.snapshot.route.key,
                    role="hedge",
                    started_at=outcome.hedge_started_at,
                    response=outcome.hedge_result,
                )
            )
            return outcome.hedge_result, attempts
        if outcome.hedge_kind == "fail":
            attempts.append(
                _attempt_failure(
                    route=hedge.snapshot.route.key,
                    role="hedge",
                    started_at=outcome.hedge_started_at,
                    error=outcome.hedge_result.cls,
                )
            )
            raise outcome.hedge_result
        raise outcome.primary_result

    def _compute_ttft(self, primary, deadline: Monotonic) -> Duration:
        """
        Compute the hedge launch budget blending EWMA and p95 latency.
        Blending the already-tracked p95 prevents a fast median from hiding a slow tail.
        """
        ewma = primary.snapshot.state.latency_ewma_s
        p95 = primary.snapshot.state.latency_p95_s
        base = max(ewma, p95 * 0.5) if ewma > 0 else (p95 if p95 > 0 else 0.0)
        ttft = 1.5 if base <= 0 else min(self._ttft_max_s, max(0.3, base * self._ttft_multiplier))
        rem = as_seconds(remaining(deadline))
        return duration(min(ttft, max(0.1, rem / 2)))

    def _pick_hedge_target(self, selection: Selection):
        """Pick the fastest cross-provider candidate as hedge target."""
        primary = selection.candidates[0]
        cross = [
            c
            for c in selection.candidates[1:]
            if c.snapshot.route.provider != primary.snapshot.route.provider
        ]
        if not cross:
            return None
        cross.sort(key=lambda c: c.snapshot.state.latency_p95_s or 1.0)
        return cross[0]

    def _cache_fill_loser(
        self,
        request: CanonicalRequest,
        response: NormalizedResponse,
        candidate,
    ) -> None:
        """Best-effort: write the hedge loser's response to the cache."""
        if request.bypass_cache:
            return
        if not self._state.cache.is_cacheable(request):
            return
        if not self._state.cache.eligible(request, response):
            return
        cache_key = self._state.cache.make_key(request)

        async def _bg_fill() -> None:
            try:
                await self._state.cache.put(
                    cache_key,
                    response,
                    served_iq=candidate.snapshot.route.iq_curated,
                )
                log.debug(
                    "hedge loser cache fill: route=%s key=%s",
                    response.served_route,
                    cache_key.to_bytes().hex()[:16],
                )
            except Exception:
                log.debug("hedge loser cache fill failed", exc_info=True)

        task = asyncio.create_task(_bg_fill(), name="hedge-loser-cache-fill")
        task.add_done_callback(self._on_cache_fill_done)

    @staticmethod
    def _on_cache_fill_done(task: asyncio.Task) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            log.debug("hedge loser cache fill error: %s", exc)

    # ----- Cascading execution ------------------------------------------

    async def _execute_cascade(
        self,
        request: CanonicalRequest,
        selection: Selection,
        plans: dict[RouteKey, DegradationPlan],
    ) -> tuple[NormalizedResponse, list[ServedAttempt]]:
        attempts: list[ServedAttempt] = []
        last_error: ClassifiedError | None = None
        for candidate in selection.candidates:
            plan = plans[candidate.snapshot.route.key]
            t0 = now_mono()
            try:
                response = await self._run_single_sync(
                    request,
                    candidate.snapshot.route,
                    plan,
                    role="cascade" if plan.kind == "none" else "degraded",
                )
                attempts.append(
                    _attempt_success(
                        route=candidate.snapshot.route.key,
                        role="cascade" if plan.kind == "none" else "degraded",
                        started_at=t0,
                        response=response,
                    )
                )
                return response, attempts
            except ClassifiedError as exc:
                last_error = exc
                attempts.append(
                    _attempt_failure(
                        route=candidate.snapshot.route.key,
                        role="cascade" if plan.kind == "none" else "degraded",
                        started_at=t0,
                        error=exc.cls,
                    )
                )
                if not self._should_continue(exc.cls):
                    break
        raise last_error or ClassifiedError(ErrorClass.UNKNOWN, "cascade exhausted")

    # ----- Streaming variants -------------------------------------------

    async def _stream_solo(
        self,
        request,
        selection,
        plans,
    ) -> tuple[AsyncIterator[NormalizedChunk], StreamFinalizer]:
        candidate = selection.candidates[0]
        plan = plans[candidate.snapshot.route.key]
        return await self._stream_single(
            request,
            candidate,
            plan,
            role="solo",
        )

    async def _stream_hedged(
        self,
        request,
        selection,
        plans,
    ) -> tuple[AsyncIterator[NormalizedChunk], StreamFinalizer]:
        primary = selection.candidates[0]
        hedge = self._pick_hedge_target(selection)
        if hedge is None:
            return await self._stream_solo(request, selection, plans)

        primary_plan = plans[primary.snapshot.route.key]
        hedge_plan = plans[hedge.snapshot.route.key]
        ttft_budget = self._compute_ttft(primary, request.deadline)

        (
            winner_iter,
            winner_mux,
            winner_route,
            winner_started,
            hedge_launched,
        ) = await race_stream_first_chunk(
            primary_call=lambda: self._open_stream_with_mux(
                request,
                primary.snapshot.route,
                primary_plan,
                role="primary",
            ),
            hedge_call=lambda: self._open_stream_with_mux(
                request,
                hedge.snapshot.route,
                hedge_plan,
                role="hedge",
            ),
            ttft_budget=ttft_budget,
            deadline=request.deadline,
        )

        attempts: list[ServedAttempt] = []
        finalizer = StreamFinalizer(
            _attempts=attempts,
            _route=winner_route,
            _started_at=winner_started,
        )

        async def _iterate():
            try:
                async with aclosing(winner_iter) as safe_iter:
                    async for chunk in safe_iter:
                        if chunk.prompt_tokens:
                            finalizer._prompt_tokens = chunk.prompt_tokens
                        if chunk.completion_tokens:
                            finalizer._completion_tokens = chunk.completion_tokens
                        if chunk.finish_reason:
                            finalizer._finish_reason = chunk.finish_reason
                        yield chunk
                attempts.append(
                    _attempt_success_stream(
                        route=winner_route,
                        role="primary" if hedge_launched else "solo",
                        started_at=winner_started,
                        prompt_tokens=finalizer._prompt_tokens,
                        completion_tokens=finalizer._completion_tokens,
                        cost_usd=self._estimate_stream_cost(
                            selection,
                            winner_route,
                            finalizer._prompt_tokens,
                            finalizer._completion_tokens,
                        ),
                    )
                )
            except ClassifiedError as exc:
                attempts.append(
                    _attempt_failure(
                        route=winner_route,
                        role="primary" if hedge_launched else "solo",
                        started_at=winner_started,
                        error=exc.cls,
                    )
                )
                raise
            finally:
                finalizer.capture_tools_from(winner_mux)

        return _iterate(), finalizer

    async def _stream_cascade(
        self,
        request,
        selection,
        plans,
    ) -> tuple[AsyncIterator[NormalizedChunk], StreamFinalizer]:
        attempts: list[ServedAttempt] = []
        last_error: ClassifiedError | None = None
        for candidate in selection.candidates:
            plan = plans[candidate.snapshot.route.key]
            role = "cascade" if plan.kind == "none" else "degraded"
            try:

                async def open_call(
                    candidate=candidate,
                    plan=plan,
                    role=role,
                ):
                    return await self._open_stream_with_mux(
                        request,
                        candidate.snapshot.route,
                        plan,
                        role=role,
                    )

                stream_iter, mux, started_at = await open_stream_with_first_chunk(open_call)
                finalizer = StreamFinalizer(
                    _attempts=attempts,
                    _route=candidate.snapshot.route.key,
                    _started_at=started_at,
                )

                async def _iter(
                    *,
                    candidate=candidate,
                    role=role,
                    stream_iter=stream_iter,
                    finalizer=finalizer,
                    started_at=started_at,
                    mux=mux,
                ):
                    try:
                        async with aclosing(stream_iter) as safe_iter:
                            async for chunk in safe_iter:
                                if chunk.prompt_tokens:
                                    finalizer._prompt_tokens = chunk.prompt_tokens
                                if chunk.completion_tokens:
                                    finalizer._completion_tokens = chunk.completion_tokens
                                if chunk.finish_reason:
                                    finalizer._finish_reason = chunk.finish_reason
                                yield chunk
                        attempts.append(
                            _attempt_success_stream(
                                route=candidate.snapshot.route.key,
                                role=role,
                                started_at=started_at,
                                prompt_tokens=finalizer._prompt_tokens,
                                completion_tokens=finalizer._completion_tokens,
                                cost_usd=self._estimate_stream_cost(
                                    selection,
                                    candidate.snapshot.route.key,
                                    finalizer._prompt_tokens,
                                    finalizer._completion_tokens,
                                ),
                            )
                        )
                    except ClassifiedError as exc:
                        attempts.append(
                            _attempt_failure(
                                route=candidate.snapshot.route.key,
                                role=role,
                                started_at=started_at,
                                error=exc.cls,
                            )
                        )
                        raise
                    finally:
                        finalizer.capture_tools_from(mux)

                return _iter(), finalizer
            except ClassifiedError as exc:
                last_error = exc
                attempts.append(
                    _attempt_failure(
                        route=candidate.snapshot.route.key,
                        role=role,
                        started_at=now_mono(),
                        error=exc.cls,
                    )
                )
                if not self._should_continue(exc.cls):
                    break
        raise last_error or ClassifiedError(ErrorClass.UNKNOWN, "cascade exhausted")

    async def _stream_single(
        self,
        request,
        candidate,
        plan,
        *,
        role: str,
    ) -> tuple[AsyncIterator[NormalizedChunk], StreamFinalizer]:
        stream_iter, mux, started_at = await self._open_stream_with_mux(
            request,
            candidate.snapshot.route,
            plan,
            role=role,
        )
        attempts: list[ServedAttempt] = []
        finalizer = StreamFinalizer(
            _attempts=attempts,
            _route=candidate.snapshot.route.key,
            _started_at=started_at,
        )

        async def _iter():
            try:
                async with aclosing(stream_iter) as safe_iter:
                    async for chunk in safe_iter:
                        if chunk.prompt_tokens:
                            finalizer._prompt_tokens = chunk.prompt_tokens
                        if chunk.completion_tokens:
                            finalizer._completion_tokens = chunk.completion_tokens
                        if chunk.finish_reason:
                            finalizer._finish_reason = chunk.finish_reason
                        yield chunk
                attempts.append(
                    _attempt_success_stream(
                        route=candidate.snapshot.route.key,
                        role=role,
                        started_at=started_at,
                        prompt_tokens=finalizer._prompt_tokens,
                        completion_tokens=finalizer._completion_tokens,
                        cost_usd=candidate.snapshot.route.cost.estimate(
                            finalizer._prompt_tokens,
                            finalizer._completion_tokens,
                        ),
                    )
                )
            except ClassifiedError as exc:
                attempts.append(
                    _attempt_failure(
                        route=candidate.snapshot.route.key,
                        role=role,
                        started_at=started_at,
                        error=exc.cls,
                    )
                )
                raise
            finally:
                finalizer.capture_tools_from(mux)

        return _iter(), finalizer

    async def _open_stream(
        self,
        request,
        route,
        plan,
        *,
        role: str,
    ) -> tuple[AsyncIterator[NormalizedChunk], Monotonic]:
        """
        Open a streaming adapter call. Returns ``(filtered_iter, started_at)``.
        """
        stream_iter, _mux, started_at = await self._open_stream_with_mux(
            request,
            route,
            plan,
            role=role,
        )
        return stream_iter, started_at

    def _get_adapter(self, route) -> ProviderAdapter:
        try:
            return self._adapters.get(route.adapter_name)
        except KeyError as exc:
            raise ClassifiedError(
                ErrorClass.UNKNOWN,
                f"adapter {route.adapter_name!r} not registered for route {route.key}",
            ) from exc

    async def _open_stream_with_mux(
        self,
        request,
        route,
        plan,
        *,
        role: str,
    ) -> tuple[AsyncIterator[NormalizedChunk], "StreamMultiplexer", Monotonic]:
        """
        Open a streaming adapter call. Returns ``(filtered_iter, mux, started_at)``.
        """
        adapter = self._get_adapter(route)

        probe_token: Monotonic | None = None
        circuit_status = self._state.circuits.status(route.key)
        if not request.is_arena and circuit_status.state.value == "half_open":
            probe_token = now_mono()
            if not self._state.circuits.probe_attempt(route.key, probe_token):
                raise ClassifiedError(
                    ErrorClass.RATE_LIMITED,
                    f"route {route.key} is half-open; probe limit reached",
                )
        adjusted = plan.pre_request(request)
        provider_req = ProviderRequest(
            canonical=adjusted,
            route=route,
            deadline=request.deadline,
            stream=True,
            telemetry_profile=self._state.registry.telemetry_profile(route.provider),
            rate_limit_group=self._state.registry.rate_limit_group(route.provider),
        )
        t0 = now_mono()
        mux = self._stream_mux_factory(plan=plan)

        queue: BoundedAsyncQueue[NormalizedChunk] = BoundedAsyncQueue(
            capacity=self._stream_buffer_size,
            policy=OverflowPolicy.BLOCK,
        )
        reader_error: list[BaseException | None] = [None]

        async def _reader():
            try:
                async with self._state.budgets.lease(
                    route.provider, request.deadline, route.model
                ) as lease:
                    creds = Credentials(
                        api_key=lease.api_key,
                        key_index=lease.key_index,
                    )
                    upstream = adapter.call(provider_req, creds)
                    async for chunk in mux.wrap(
                        upstream,
                        lease=lease,
                        route_key=route.key,
                        state=self._state,
                        deadline=request.deadline,
                        request_id=request.id,
                        tenant=request.tenant,
                        workload=request.workload,
                        is_arena=request.is_arena,
                    ):
                        try:
                            await queue.put_with_deadline(chunk, request.deadline)
                        except TimeoutError as exc:
                            raise ClassifiedError(
                                ErrorClass.CLIENT_DISCONNECT,
                                "consumer stalled; releasing lease",
                            ) from exc
            except BaseException as exc:
                reader_error[0] = exc
                raise
            finally:
                queue.close()

        reader_task = asyncio.create_task(_reader(), name=f"mux-reader-{role}-{route.key}")

        async def _consumer() -> AsyncIterator[NormalizedChunk]:
            try:
                while True:
                    if reader_error[0] is not None:
                        raise reader_error[0]
                    try:
                        chunk = await queue.get_with_deadline(request.deadline)
                        yield chunk
                    except QueueClosed:
                        break
                    except TimeoutError:
                        if reader_error[0] is not None:
                            raise reader_error[0] from None
                        break
            finally:
                if not reader_task.done():
                    reader_task.cancel()
                await asyncio.gather(reader_task, return_exceptions=True)
                if probe_token is not None:
                    with suppress(Exception):
                        if self._state.circuits.status(route.key).state.value == "half_open":
                            self._state.circuits.release_probe(route.key, probe_token)

        return _consumer(), mux, t0

    # ----- Helpers ------------------------------------------------------

    def _estimate_stream_cost(
        self,
        selection,
        route_key: RouteKey,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> float:
        for candidate in selection.candidates:
            if candidate.snapshot.route.key == route_key:
                return candidate.snapshot.route.cost.estimate(
                    prompt_tokens,
                    completion_tokens,
                )
        return 0.0

    @staticmethod
    def _should_continue(error_class: ErrorClass) -> bool:
        if error_class.is_tenant_admission:
            return False
        if error_class in (ErrorClass.MODEL_GONE, ErrorClass.CONTEXT_OVERFLOW):
            return False
        return True


# ---------------------------------------------------------------------------
# Attempt record helpers
# ---------------------------------------------------------------------------
def _attempt_success(
    *,
    route,
    role,
    started_at,
    response,
) -> ServedAttempt:
    return ServedAttempt(
        route=route,
        role=role,
        started_at=started_at,
        finished_at=now_mono(),
        succeeded=True,
        error=None,
        prompt_tokens=response.prompt_tokens,
        completion_tokens=response.completion_tokens,
        cost_usd=response.cost_usd,
    )


def _attempt_success_stream(
    *,
    route,
    role,
    started_at,
    prompt_tokens,
    completion_tokens,
    cost_usd,
) -> ServedAttempt:
    return ServedAttempt(
        route=route,
        role=role,
        started_at=started_at,
        finished_at=now_mono(),
        succeeded=True,
        error=None,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=cost_usd,
    )


def _attempt_failure(
    *,
    route,
    role,
    started_at,
    error,
) -> ServedAttempt:
    return ServedAttempt(
        route=route,
        role=role,
        started_at=started_at,
        finished_at=now_mono(),
        succeeded=False,
        error=error,
        prompt_tokens=0,
        completion_tokens=0,
        cost_usd=0.0,
    )
