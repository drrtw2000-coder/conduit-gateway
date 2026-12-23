"""
The one true request lifecycle.

``serve()`` and ``serve_stream()`` are the only public entrypoints.
Every frontend (OpenAI, Anthropic, Ollama) goes through one of these
two functions. They orchestrate:

1. Admission (tenant policy, budget, body size -- done at edge, re-checked)
2. Workload classification (Brain.classify)
3. Token estimation (per-route via the matching tokenizer)
4. Cache lookup with quality floor
5. Route selection (Brain.select)
6. Execution with hedging/degradation (Executor)
7. Cache write
8. Outcome emission to StateBus and Brain.session_tracker

Streaming cancellation discipline
---------------------------------
The ``_serve_streaming`` path is the only place where the
``Finalizer`` future is set. It MUST be set on every exit path
(success, classified error, client disconnect, unexpected exception)
so that ``await result.finalize.get()`` in the frontend (e.g.
``openai.py``) never hangs forever.

The ``_wrapped`` async generator uses an explicit
``except BaseException`` clause to catch ``CancelledError`` and
``GeneratorExit`` (both ``BaseException`` subclasses in Python
3.8+). The finalizer is set with a ``GatewayError(499)`` so the
frontend's ``await finalize.get()`` returns cleanly, then the
exception is re-raised so the ASGI server can clean up the TCP
connection.

The ``aclosing(chunks)`` wrapper ensures the inner iterator chain
(executor._iter -> _BufferedAsyncIterator -> stream_mux.wrap ->
adapter.call) gets aclose()'d on cancellation, so every nested
finally runs and every budget report fires.

Hedge billing semantics
-----------------------
The user requested one completion and pays for the winning response
only. The loser's cost is an internal gateway expense (hedging is a
reliability mechanism, not a user-facing feature). The lifecycle
emits the winner's ``Outcome`` with ``bill_tenant=True`` (the
default) and the loser's with ``bill_tenant=False``. The
``StateBus.emit`` respects this flag: ``True`` triggers
``tenants.record_usage``; ``False`` skips it. The bandit and
metrics still see the loser's full cost and tokens via the
projector and the bus subscriber list (respectively).

Streaming tool capture
----------------------
The executor's ``_iter`` generators call
``stream_finalizer.capture_tools_from(mux)`` in their ``finally``
block, which pulls the accumulated tool calls from the mux via
``mux.finalize_tools()``. The lifecycle's ``build_response``
call (via ``stream_finalizer.build_response(accumulated_text)``)
then includes both text and tool parts in the final
``NormalizedResponse``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import logging
from contextlib import aclosing
from dataclasses import replace
from typing import TYPE_CHECKING, Final

from brain.prompt_cache import PromptCacheTracker
from brain.router import is_explicit_pin
from kernel.clock import (
    Duration,
    Monotonic,
    as_seconds,
    duration,
    now_mono,
    now_wall,
)
from kernel.errors import ClassifiedError, ErrorClass, GatewayError
from kernel.identity import RouteKey
from kernel.types import (
    CanonicalRequest,
    Capability,
    NormalizedResponse,
    Outcome,
    ResponseFormatJsonObject,
    ResponseFormatJsonSchema,
    WorkloadClass,
)
from orchestration.executor import Executor
from orchestration.results import Finalizer, Result, ServedAttempt, StreamingResult
from orchestration.singleflight import SingleFlight
from orchestration.tokenize.registry import TokenizerRegistry
from orchestration.workload_classifier import enrich_workload
from telemetry.context import RequestContext, clear_context, get_context, set_context
from telemetry.replay import ReplayRecord, ReplaySink

if TYPE_CHECKING:
    from brain.router import Brain
    from effects.learning.shadow import ShadowMirror
    from orchestration.executor import StreamFinalizer
    from state.wire import StateLayer


__all__ = ["Lifecycle"]


log = logging.getLogger(__name__)

# T5-D: PROBE (eval, shadow, capability-restore, judge) traffic bypasses the
# ASGI admission gate, so it can starve user traffic for budget slots under
# load. When system-wide semaphore utilization reaches this threshold, internal
# PROBE requests are deferred (not rejected permanently) at the lifecycle entry
# point, before any scoring/filtering work is wasted.
_PROBE_DEFER_UTILIZATION_THRESHOLD: Final[float] = 0.85


class Lifecycle:
    """Single owner of the request flow."""

    def __init__(
        self,
        *,
        brain: "Brain",
        state: "StateLayer",
        executor: Executor,
        tokenizers: TokenizerRegistry,
        background=None,
        replay_sink: ReplaySink | None = None,
        cpu_executor: concurrent.futures.ThreadPoolExecutor | None = None,
    ) -> None:
        self._brain = brain
        self._state = state
        self._executor = executor
        self._tokenizers = tokenizers
        self._background = background
        self._shadow: ShadowMirror | None = None
        self._replay_sink = replay_sink
        self._cpu_executor = cpu_executor
        self._prompt_cache_tracker = PromptCacheTracker()
        # T5-C: coalesce identical in-flight requests so only one upstream
        # call runs and all concurrent waiters share the result.
        self._singleflight = SingleFlight()

    def attach_shadow(self, shadow: ShadowMirror | None) -> None:
        self._shadow = shadow

    def attach_replay(self, replay_sink: ReplaySink) -> None:
        self._replay_sink = replay_sink

    def _should_defer_probe(self, request: CanonicalRequest) -> bool:
        """
        T5-D: defer internal PROBE traffic when the system is under load.

        Returns True only if the request is ``WorkloadClass.PROBE`` and the
        system is genuinely saturated (no provider has capacity, or global
        semaphore utilization is at/above the threshold). User traffic never
        hits this path.
        """
        if request.workload != WorkloadClass.PROBE:
            return False

        # Providers participating in the current route snapshot.
        snapshot = self._state.bus.snapshot()
        providers = {s.route.provider for s in snapshot.routes}
        if not providers:
            # No routes at all — nothing to serve against; defer probe.
            return True

        # If every provider is out of rate/key headroom, defer.
        if not any(self._state.budgets.has_capacity(p) for p in providers):
            return True

        # Global semaphore utilization across all providers.
        budgets_snap = self._state.budgets.snapshot()
        total_capacity = 0
        total_available = 0
        for prov_info in budgets_snap.values():
            cap = prov_info.get("sem_capacity", 0)
            avail = prov_info.get("sem_available", 0)
            if isinstance(cap, int) and isinstance(avail, int):
                total_capacity += cap
                total_available += avail

        if total_capacity == 0:
            # No semaphores configured; nothing to measure, allow.
            return False

        utilization = 1.0 - (total_available / total_capacity)
        return utilization >= _PROBE_DEFER_UTILIZATION_THRESHOLD

    def _reject_deferred_probe(self) -> ClassifiedError:
        return ClassifiedError(
            ErrorClass.RATE_LIMITED,
            f"PROBE traffic deferred: system utilization >= "
            f"{_PROBE_DEFER_UTILIZATION_THRESHOLD:.0%}",
        )

    async def serve(self, request: CanonicalRequest) -> Result:
        if request.stream:
            raise ValueError("serve() called on streaming request; use serve_stream()")

        # T5-D: PROBE priority demotion — defer internal probe traffic under load.
        if self._should_defer_probe(request):
            raise self._reject_deferred_probe()

        token = self._ensure_request_context(request)
        try:
            enriched = await self._enrich(request)
            log.info(
                "[%s] SERVE SYNC  model=%r  workload=%s  caps=%s  est_tokens=%d",
                request.id,
                request.requested_model,
                enriched.workload,
                enriched.capability_requirement,
                enriched.estimated_input_tokens,
            )
            return await self._serve_sync(enriched)
        finally:
            if token is not None:
                clear_context(token)

    async def serve_stream(self, request: CanonicalRequest) -> StreamingResult:
        if not request.stream:
            raise ValueError("serve_stream() called on non-streaming request")

        # T5-D: PROBE priority demotion — defer internal probe traffic under load.
        if self._should_defer_probe(request):
            raise self._reject_deferred_probe()

        token = self._ensure_request_context(request)
        try:
            enriched = await self._enrich(request)
            log.info(
                "[%s] SERVE STREAM  model=%r  workload=%s  caps=%s  est_tokens=%d",
                request.id,
                request.requested_model,
                enriched.workload,
                enriched.capability_requirement,
                enriched.estimated_input_tokens,
            )
            return await self._serve_streaming(enriched)
        finally:
            if token is not None:
                clear_context(token)

    def _ensure_request_context(
        self,
        request: CanonicalRequest,
    ) -> contextvars.Token[RequestContext | None] | None:
        current = get_context()
        if current is not None and current.request_id == request.id:
            return None
        return set_context(
            RequestContext(
                request_id=request.id,
                tenant=request.tenant,
                session=request.session,
            )
        )

    async def _serve_sync(self, request: CanonicalRequest) -> Result:
        t0 = now_mono()

        cache_key = None
        if self._state.cache.is_cacheable(request) and not request.bypass_cache:
            # Offload synchronous CPU-bound hashing to thread pool
            cache_key = await asyncio.to_thread(self._state.cache.make_key, request)
            tenant_policy = self._state.tenants.policy(request.tenant)
            entry = await self._state.cache.get(cache_key, min_iq=tenant_policy.min_iq)
            if entry is not None:
                log.info("[%s] cache hit", request.id)
                # 4.2: account cache hits for tenant RPM/TPM fairness (cost=0, no
                # provider tokens consumed; do NOT emit an Outcome — a cache hit
                # must not mutate the served route's success posterior).
                resp = entry.response
                self._state.tenants.record_usage(
                    request.tenant,
                    0.0,
                    resp.prompt_tokens + resp.completion_tokens,
                )
                return self._build_cached_result(request, entry, t0)

        decision = self._select(request)

        async def _execute() -> tuple[NormalizedResponse, tuple[ServedAttempt, ...]]:
            return await self._executor.execute_sync(
                request=request,
                selection=decision.selection,
                workload=decision.workload,
            )

        try:
            # T5-C: coalesce identical in-flight requests. When cache_key is
            # available, concurrent requests with the same key share a single
            # upstream execution. Requests without a cache key (non-cacheable)
            # execute normally.
            if cache_key is not None:
                response, attempts = await self._singleflight.do(cache_key.to_bytes(), _execute)
            else:
                response, attempts = await _execute()
        except ClassifiedError as exc:
            log.warning(
                "[%s] SERVE FAILED  error=%s  detail=%s",
                request.id,
                exc.cls.value,
                str(exc)[:200],
            )
            self._emit_failure(
                request,
                decision.workload,
                attempts=(),
                error=exc.cls,
            )
            raise GatewayError(
                status=_http_status_for(exc.cls),
                detail=str(exc),
                cause=exc,
            ) from exc

        result = Result(
            request_id=request.id,
            tenant=request.tenant,
            workload=decision.workload,
            response=response,
            attempts=tuple(attempts),
            cache_hit=False,
            served_at=now_wall(),
            total_latency_s=as_seconds(_elapsed(t0)),
        )

        if (
            cache_key is not None
            and not request.bypass_cache
            and self._state.cache.eligible(request, response)
        ):
            await self._state.cache.put(
                cache_key,
                response,
                served_iq=self._find_served_iq(response.served_route, decision.selection),
            )

        # Record a warm prompt-cache hit for future requests with the same
        # content prefix (system prompt + first user message).
        if not request.system.is_empty or request.messages:
            system_text = request.system.text_only()
            first_msg_text = request.messages[0].content.text_only() if request.messages else ""
            prefix = PromptCacheTracker.prefix_hash(system_text, first_msg_text)
            self._prompt_cache_tracker.record(
                request.tenant,
                prefix,
                response.served_route,
            )

        if self._shadow is not None:
            self._shadow.observe_primary(request, response, decision.selection)

        self._emit_success(
            request,
            decision.workload,
            result.attempts,
            response,
        )
        log.info(
            "[%s] SERVE OK  route=%s  latency=%.3fs  cache=%s  attempts=%d",
            request.id,
            response.served_route,
            result.total_latency_s,
            result.cache_hit,
            len(result.attempts),
        )
        return result

    async def _serve_streaming(
        self,
        request: CanonicalRequest,
    ) -> StreamingResult:
        decision = self._select(request)
        # ARCHITECTURAL FIX: Bind finalizer to request deadline
        finalizer = Finalizer(deadline=request.deadline)
        chunks, finalize_data = await self._executor.execute_stream(
            request=request,
            selection=decision.selection,
            workload=decision.workload,
        )

        stream_finalizer: "StreamFinalizer" = finalize_data

        async def _wrapped():
            t0 = now_mono()
            accumulated: list[str] = []
            try:
                # ``aclosing`` guarantees the inner iterator chain is
                # aclose()'d on cancellation, so every nested finally
                # runs and every budget report fires.
                async with aclosing(chunks) as safe_chunks:
                    async for chunk in safe_chunks:
                        if chunk.content_delta:
                            accumulated.append(chunk.content_delta)
                        yield chunk
            except ClassifiedError as exc:
                # GOD-LEVEL FIX: Eradicate the streaming blackhole.
                # Previously this branch was silent — no log line was
                # produced, making mid-stream upstream failures
                # invisible in observability tooling.
                log.warning(
                    "[%s] STREAM FAILED  error=%s  detail=%s",
                    request.id,
                    exc.cls.value,
                    str(exc)[:200],
                )
                # Upstream failure (provider 4xx/5xx classified by
                # the adapter). Emit failure outcome so the bandit
                # learns, and set the finalizer with a GatewayError
                # so the frontend can return a clean error.
                self._emit_failure(
                    request,
                    decision.workload,
                    attempts=stream_finalizer.attempts(),
                    error=exc.cls,
                )
                finalizer.set_error(
                    GatewayError(
                        status=_http_status_for(exc.cls),
                        detail=str(exc),
                        cause=exc,
                    )
                )
                return
            except Exception as exc:
                # Unexpected exception (bug, network blip, etc.).
                # Still set the finalizer so the frontend's
                # ``await finalize.get()`` returns.
                log.exception(
                    "[%s] unexpected exception in stream",
                    request.id,
                )
                finalizer.set_error(GatewayError(status=500, detail=str(exc)))
                return
            except BaseException:
                # ``CancelledError`` and ``GeneratorExit`` are
                # ``BaseException`` subclasses (not ``Exception``) in
                # Python 3.8+. They bypass the ``except Exception``
                # clause above. This clause catches them, sets the
                # finalizer so the frontend's ``await finalize.get()``
                # returns cleanly, and re-raises so the ASGI server
                # can clean up the TCP connection.
                #
                # We do NOT emit a failure outcome here: a client
                # disconnect is not a route failure. The budget
                # report in ``stream_mux.wrap`` already recorded the
                # disconnect with ``CLIENT_DISCONNECT`` (which does
                # not open the circuit), and the bandit's posterior
                # is left untouched (the lifecycle's normal emission
                # path is skipped).
                finalizer.set_error(
                    GatewayError(
                        status=499,
                        detail="client disconnected",
                    )
                )
                raise
            else:
                # Stream drained naturally. Build the response,
                # emit success, and set the finalizer with the Result.
                #
                # ``stream_finalizer.build_response`` includes both
                # the accumulated text and the tool calls captured
                # by the mux (via ``capture_tools_from`` in the
                # executor's ``_iter`` finally block).
                response = stream_finalizer.build_response(
                    "".join(accumulated),
                )
                result = Result(
                    request_id=request.id,
                    tenant=request.tenant,
                    workload=decision.workload,
                    response=response,
                    attempts=stream_finalizer.attempts(),
                    cache_hit=False,
                    served_at=now_wall(),
                    total_latency_s=as_seconds(_elapsed(t0)),
                )
                self._emit_success(
                    request,
                    decision.workload,
                    result.attempts,
                    response,
                )
                # Record a warm prompt-cache hit for future requests with
                # the same content prefix (system prompt + first user message).
                if not request.system.is_empty or request.messages:
                    system_text = request.system.text_only()
                    first_msg_text = (
                        request.messages[0].content.text_only() if request.messages else ""
                    )
                    prefix = PromptCacheTracker.prefix_hash(system_text, first_msg_text)
                    self._prompt_cache_tracker.record(
                        request.tenant,
                        prefix,
                        response.served_route,
                    )
                finalizer.set(result)

        return StreamingResult(
            request_id=request.id,
            tenant=request.tenant,
            workload=decision.workload,
            chunks=_wrapped(),
            finalize=finalizer,
        )

    async def _enrich(self, request: CanonicalRequest) -> CanonicalRequest:
        # 1. Virtual Model Interception
        workload = request.workload
        req_model = request.requested_model
        req_provider = request.requested_provider

        if req_model is not None:
            model_str = str(req_model).lower()
            if model_str == "gateway-max":
                workload = WorkloadClass.MAX
                # CRITICAL: Nullify model and provider so the Brain evaluates the whole registry
                req_model = None
                req_provider = None
            elif model_str == "gateway-turbo":
                workload = WorkloadClass.TURBO
                req_model = None
                req_provider = None
            elif model_str == "gateway-auto":
                # CRITICAL FIX: Nullify model BEFORE text classification to prevent
                # the "gateway-auto" string from polluting heuristic model-name parsing.
                req_model = None
                req_provider = None
                # Auto falls back to the text classifier to guess the best SLA
                workload = enrich_workload(
                    replace(request, requested_model=None, requested_provider=None)
                )

        # 2. Fallback to text classification if no explicit workload set
        if workload is None:
            workload = enrich_workload(request)

        # 3. Capability Derivation
        caps = Capability.CHAT
        if request.stream:
            caps |= Capability.STREAMING
        if request.tools:
            caps |= Capability.TOOLS
        if isinstance(request.response_format, ResponseFormatJsonObject):
            caps |= Capability.JSON_MODE
        if isinstance(request.response_format, ResponseFormatJsonSchema):
            caps |= Capability.JSON_SCHEMA
        if not request.system.is_empty:
            caps |= Capability.SYSTEM_PROMPT
        if request.sampling.stop:
            caps |= Capability.STOP_SEQUENCES
        for m in request.messages:
            if m.content.has_images():
                caps |= Capability.VISION

        # 4. Tokenizer Selection
        adapter_name = "openai_compat"
        if req_provider:
            prov_str = str(req_provider).lower()
            if "anthropic" in prov_str:
                adapter_name = "anthropic"
            elif "gemini" in prov_str:
                adapter_name = "gemini"

        # 5. Tokenization (Async to prevent event loop blocking)
        loop = asyncio.get_running_loop()
        est_tokens = await loop.run_in_executor(
            self._cpu_executor,
            self._tokenizers.get(adapter_name).count,
            request,
            req_model or "auto",  # type: ignore[arg-type]
        )
        if est_tokens > 24_000:
            caps |= Capability.LONG_CONTEXT

        # 6. Reconstruct Request with Nullifications
        return replace(
            request,
            workload=workload,
            estimated_input_tokens=est_tokens,
            capability_requirement=caps,
            requested_model=req_model,  # CRITICAL: Apply nullification
            requested_provider=req_provider,  # CRITICAL: Apply nullification
        )

    def _select(self, request: CanonicalRequest):
        snapshot = self._state.bus.snapshot()
        provider_availability = {
            p: self._state.budgets.availability(p)
            for p in {s.route.provider for s in snapshot.routes}
        }

        # Hard filter dead providers if any alive providers exist
        has_alive = any(v > 0.0 for v in provider_availability.values())
        if has_alive:
            alive_routes = tuple(
                rs
                for rs in snapshot.routes
                if provider_availability.get(rs.route.provider, 0.0) > 0.0
                or (
                    is_explicit_pin(request)
                    and rs.route.provider == request.requested_provider
                    and (
                        str(rs.route.model).lower() == str(request.requested_model).lower()
                        or str(rs.route.model)
                        .lower()
                        .endswith("/" + str(request.requested_model).lower())
                        or str(request.requested_model)
                        .lower()
                        .endswith("/" + str(rs.route.model).lower())
                    )
                )
            )
            if len(alive_routes) != len(snapshot.routes):
                snapshot = replace(snapshot, routes=alive_routes)

        tenant_policy = self._state.tenants.policy(request.tenant)

        # Compute warm prompt-cache hits for this tenant + content prefix.
        prompt_cache_hits = frozenset()
        if not request.system.is_empty or request.messages:
            system_text = request.system.text_only()
            first_msg_text = request.messages[0].content.text_only() if request.messages else ""
            prefix = PromptCacheTracker.prefix_hash(system_text, first_msg_text)
            prompt_cache_hits = self._prompt_cache_tracker.hits_for(
                request.tenant,
                prefix,
            )

        decision = self._brain.select(
            request,
            snapshot,
            provider_availability=provider_availability,
            prompt_cache_hits=prompt_cache_hits,
            tenant_policy=tenant_policy,
        )
        log.info(
            "[%s] SELECT  candidates=%d  fast_path=%s  explored=%s  winner=%s",
            request.id,
            len(decision.selection.candidates),
            decision.fast_path_hit,
            decision.explored,
            decision.selection.candidates[0].snapshot.route.key
            if decision.selection.candidates
            else "none",
        )
        if not request.is_arena:
            # C5: pass the decision-time state_version through so the
            # replay record reflects the snapshot the decision was made on,
            # not a possibly-newer one captured by re-snapshotting.
            self._record_replay(request, decision, snapshot.state_version)
        return decision

    def _record_replay(
        self,
        request: CanonicalRequest,
        decision,
        state_version: int,
    ) -> None:
        if self._replay_sink is None or not decision.selection.candidates:
            return
        winner = decision.selection.candidates[0]
        alternatives = tuple(
            (candidate.snapshot.route.key, candidate.score)
            for candidate in decision.selection.candidates[1:6]
        )
        self._replay_sink.push(
            ReplayRecord(
                request_id=request.id,
                ts=now_wall(),
                workload=decision.workload,
                winning_route=winner.snapshot.route.key,
                winning_score=winner.score,
                winning_features=winner.features,
                alternatives=alternatives,
                state_version=state_version,
            )
        )

    def _build_cached_result(
        self,
        request: CanonicalRequest,
        entry,
        t0: Monotonic,
    ) -> Result:
        return Result(
            request_id=request.id,
            tenant=request.tenant,
            workload=request.workload or WorkloadClass.CHAT,
            response=entry.response,
            attempts=(),
            cache_hit=True,
            served_at=now_wall(),
            total_latency_s=as_seconds(_elapsed(t0)),
        )

    def _find_served_iq(
        self,
        served_route: RouteKey,
        selection,
    ) -> int:
        for c in selection.candidates:
            if c.snapshot.route.key == served_route:
                return c.snapshot.route.iq_curated
        return 0

    def _emit_success(
        self,
        request: CanonicalRequest,
        workload: WorkloadClass,
        attempts: tuple[ServedAttempt, ...],
        response: NormalizedResponse,
    ) -> None:
        if request.is_arena:
            return
        """
        Emit outcomes for every attempt.

        Billing rule: only the WINNING attempt is billed to the
        tenant. Losing attempts (e.g. a hedge that lost to the
        primary, or a cascade candidate that failed) carry
        ``bill_tenant=False`` so ``StateBus.emit`` skips
        ``tenants.record_usage``. The bandit and metrics still see
        the full cost/tokens via the projector and bus subscribers.

        The "winner" is the first succeeded attempt in the tuple
        (the executor orders attempts so the winning arm comes
        first in the ``attempts`` list passed to ``_emit_success``).
        """
        winning_attempt = next(
            (a for a in attempts if a.succeeded),
            None,
        )
        for attempt in attempts:
            bill_tenant = attempt is winning_attempt
            outcome = Outcome(
                request_id=request.id,
                tenant=request.tenant,
                route=attempt.route,
                workload=workload,
                succeeded=attempt.succeeded,
                error_class=attempt.error.value if attempt.error else None,
                latency_s=attempt.latency_s,
                prompt_tokens=attempt.prompt_tokens,
                completion_tokens=attempt.completion_tokens,
                cost_usd=attempt.cost_usd,
                at=attempt.finished_at,
                bill_tenant=bill_tenant,
            )
            self._state.bus.emit(outcome)
        if winning_attempt is not None:
            self._brain.record_outcome_for_session(
                request,
                winning_attempt.route,
                workload,
                succeeded=True,
                error=None,
            )

    def _emit_failure(
        self,
        request: CanonicalRequest,
        workload: WorkloadClass,
        attempts: tuple[ServedAttempt, ...],
        error: ErrorClass,
    ) -> None:
        if request.is_arena:
            return
        # Failure path: no attempt succeeded, so nothing is billed.
        # Emit ``bill_tenant=False`` for all attempts so the tenant's
        # daily budget is not charged for a failed request. The
        # gateway absorbs the cost of the failed attempt as a
        # reliability expense.
        for attempt in attempts:
            outcome = Outcome(
                request_id=request.id,
                tenant=request.tenant,
                route=attempt.route,
                workload=workload,
                succeeded=False,
                error_class=(attempt.error or error).value,
                latency_s=attempt.latency_s,
                prompt_tokens=attempt.prompt_tokens,
                completion_tokens=attempt.completion_tokens,
                cost_usd=attempt.cost_usd,
                at=attempt.finished_at,
                bill_tenant=False,
            )
            self._state.bus.emit(outcome)
        if attempts:
            self._brain.record_outcome_for_session(
                request,
                attempts[0].route,
                workload,
                succeeded=False,
                error=error,
            )


def _elapsed(start: Monotonic) -> Duration:
    return duration(float(now_mono()) - float(start))


def _http_status_for(cls: ErrorClass) -> int:
    if cls == ErrorClass.CONTEXT_OVERFLOW:
        return 413
    if cls == ErrorClass.MODEL_GONE:
        return 404
    if cls == ErrorClass.RATE_LIMITED:
        return 429
    if cls == ErrorClass.AUTH_INVALID:
        return 401
    if cls == ErrorClass.PAYMENT_REQUIRED:
        return 402
    if cls == ErrorClass.PROVIDER_BLOCKED:
        return 403
    if cls.is_capability_mismatch:
        return 400
    if cls.is_tenant_admission:
        return 429
    if cls == ErrorClass.UPSTREAM_5XX:
        return 502
    return 503
