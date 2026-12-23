"""
Eval loop — runs on the background loop at a configurable interval.

Each sweep:
1. Loads eval prompts from YAML.
2. Selects enabled routes that are not circuit-open.
3. Forces each candidate route by provider/model.
4. Bypasses cache and fast path.
5. Paces calls with eval_pace_s.
6. Stops when daily eval budget is exhausted.

All outcomes are emitted as EvalOutcome.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Protocol

from effects.learning.judge import JudgeResult
from effects.learning.prompts import EvalPrompt, load_eval_prompts
from kernel.clock import duration, now_mono
from kernel.identity import RequestId, RouteKey, SessionId, TenantId
from kernel.types import (
    CanonicalRequest,
    Capability,
    Content,
    EvalOutcome,
    Message,
    ResponseFormatJsonSchema,
    ResponseFormatText,
    Route,
    SamplingParams,
    WorkloadClass,
)

if TYPE_CHECKING:
    from ops.background import BackgroundLoop
    from ops.settings import LearningSettings
    from orchestration.results import Result
    from state.wire import StateLayer

__all__ = ["EvalLoop"]


class _Lifecycle(Protocol):
    async def serve(self, request: CanonicalRequest) -> "Result": ...


class _Judge(Protocol):
    async def grade(
        self,
        *,
        prompt: str,
        reference: str,
        response: str,
        workload: WorkloadClass,
    ) -> JudgeResult: ...


log = logging.getLogger(__name__)

EVAL_TENANT = TenantId("eval")


class EvalLoop:
    """Background eval loop that measures route quality."""

    def __init__(
        self,
        lifecycle: _Lifecycle,
        state: "StateLayer",
        judge: _Judge,
        background: "BackgroundLoop",
        settings: "LearningSettings",
    ) -> None:
        self._lifecycle = lifecycle
        self._state = state
        self._judge = judge
        self._background = background
        self._settings = settings
        self._running = False
        self._session_id = SessionId("eval-loop")

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._background.submit(self._run(), name="eval-loop")
        log.info("Eval loop started (interval=%ss)", self._settings.eval_interval_s)

    async def stop(self) -> None:
        self._running = False

    async def _run(self) -> None:
        while self._running:
            try:
                await self._sweep()
            except Exception as exc:
                log.warning("eval attempt failed: %s", exc)
                log.exception("Eval sweep failed")
            await asyncio.sleep(self._settings.eval_interval_s)

    async def _sweep(self) -> None:
        prompts = load_eval_prompts(self._settings.eval_prompts_path)
        if not prompts:
            log.warning("No eval prompts loaded; skipping sweep")
            return

        snapshot = self._state.bus.snapshot()
        # Select enabled, not circuit-open routes
        candidates = [
            sr for sr in snapshot.routes if sr.route.enabled and sr.state.circuit.state != "open"
        ]
        if not candidates:
            log.info("No eligible routes for eval sweep")
            return

        # Determine daily budget
        total_spend_today = sum(
            usage.cost_today_usd for usage in self._state.tenants.all_usage_today().values()
        )
        ratio_limit = total_spend_today * self._settings.eval_budget_ratio
        abs_limit = self._settings.eval_budget_ceiling_usd or float("inf")
        remaining_budget = min(ratio_limit, abs_limit)
        if remaining_budget <= 0 and total_spend_today == 0:
            remaining_budget = 0.01
        if remaining_budget <= 0:
            limit = min(ratio_limit, abs_limit)
            log.warning(
                "Eval budget exhausted (spent=%s, limit=%s)",
                total_spend_today,
                limit,
            )

        sweep_start = now_mono()
        prompts_to_use = prompts[: self._settings.eval_prompts_per_route]

        for route_snap in candidates:
            if not self._running:
                break
            # Check budget
            if remaining_budget <= 0:
                log.info("Eval budget exhausted; stopping sweep")
                break
            # Check sweep time
            elapsed = float(now_mono()) - float(sweep_start)
            if elapsed > self._settings.eval_max_sweep_s:
                log.info("Eval sweep max time reached; stopping")
                break

            for prompt in prompts_to_use:
                if not self._running or remaining_budget <= 0:
                    break
                try:
                    cost = await self._evaluate_route(route_snap.route, prompt)
                    remaining_budget -= cost
                except Exception as exc:
                    log.warning("eval attempt failed: %s", exc)
                    log.exception(
                        "Eval failed for route %s prompt %s",
                        route_snap.route.key,
                        prompt.id,
                    )
                await asyncio.sleep(self._settings.eval_pace_s)

        log.info(
            "Eval sweep complete (routes=%d, budget_remaining=%s)",
            len(candidates),
            remaining_budget,
        )

    async def _evaluate_route(self, route: Route, prompt: EvalPrompt) -> float:
        """Evaluate a single route with a single prompt. Returns cost."""
        now = now_mono()
        request_id = RequestId(f"eval-{route.key}-{now}")

        response_format: ResponseFormatText | ResponseFormatJsonSchema
        capability_requirement = Capability.NONE
        if prompt.workload == WorkloadClass.EXTRACT:
            response_format = ResponseFormatJsonSchema(
                name="eval_response",
                schema_json=(
                    '{"type":"object","properties":{"answer":{"type":"string"}},'
                    '"required":["answer"]}'
                ),
            )
            capability_requirement = Capability.JSON_SCHEMA
        else:
            response_format = ResponseFormatText()

        request = CanonicalRequest(
            id=request_id,
            tenant=EVAL_TENANT,
            session=self._session_id,
            received_at=now,
            deadline=now + duration(60.0),
            system=Content.empty(),
            messages=(Message(role="user", content=Content.text(prompt.prompt)),),
            tools=(),
            tool_choice=None,  # type: ignore[arg-type]
            response_format=response_format,
            sampling=SamplingParams(max_tokens=512, temperature=0.0),
            stream=False,
            requested_model=route.model,
            requested_provider=route.provider,
            workload=prompt.workload,
            capability_requirement=capability_requirement,
            bypass_cache=True,
            bypass_fast_path=True,
        )

        try:
            # T5-A: marshal the serve() call back to the serving loop so the
            # budget lease / FairSemaphore run there. Fall back to a direct
            # call when no background loop is wired (e.g. tests).
            if self._background is not None:
                result = await self._background.run_on_serving_loop(self._lifecycle.serve(request))
            else:
                result = await self._lifecycle.serve(request)
            target_text = result.response.content.text_only()
            target_cost = result.response.cost_usd

            # Judge the response
            judge_result = await self._judge.grade(
                prompt=prompt.prompt,
                reference=prompt.reference,
                response=target_text,
                workload=prompt.workload,
            )

            total_cost = target_cost + judge_result.cost_usd

            # Emit eval outcome
            eval_outcome = EvalOutcome(
                request_id=request_id,
                tenant=EVAL_TENANT,
                route=route.key,
                workload=prompt.workload,
                score=judge_result.score,
                dimensions=judge_result.dimensions,
                judge_route=judge_result.judge_route,
                cost_usd=total_cost,
                source="eval_loop",
                at=now_mono(),
            )
            self._state.bus.emit_eval(eval_outcome)
            return total_cost

        except Exception as exc:
            log.warning("eval attempt failed: %s", exc)
            eval_outcome = EvalOutcome(
                request_id=request_id,
                tenant=EVAL_TENANT,
                route=route.key,
                workload=prompt.workload,
                score=0.0,
                dimensions={"serve_error": 1.0},
                judge_route=RouteKey("judge"),
                cost_usd=0.0,
                source="eval_loop",
                at=now_mono(),
            )
            self._state.bus.emit_eval(eval_outcome)
            raise
