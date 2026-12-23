"""
Judge: dogfoods the gateway for quality evaluation.

The Judge uses Lifecycle.serve() with WorkloadClass.PROBE and JSON schema
to grade responses or compare primary vs. shadow responses.

Key design decisions:
- Judge calls go through the same Lifecycle pipeline as production requests.
- Judge requests use WorkloadClass.PROBE so they are distinguishable.
- Judge responses are validated against a JSON schema for structured output.
- Invalid judge JSON returns score 0.0 and logs a critical error.
- Judge call failures raise ClassifiedError.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from kernel.clock import duration, now_mono
from kernel.identity import (
    ModelName,
    ProviderName,
    RequestId,
    RouteKey,
    SessionId,
    TenantId,
    parse_route_key,
)
from kernel.types import (
    CanonicalRequest,
    Capability,
    Content,
    Message,
    ResponseFormatJsonSchema,
    SamplingParams,
    WorkloadClass,
)

if TYPE_CHECKING:
    from ops.background import BackgroundLoop
    from orchestration.lifecycle import Lifecycle

__all__ = ["CompareResult", "Judge", "JudgeResult"]


log = logging.getLogger(__name__)

_JUDGE_SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {
            "score": {"type": "number", "minimum": 0, "maximum": 100},
            "accuracy": {"type": "number", "minimum": 0, "maximum": 100},
            "format_adherence": {"type": "number", "minimum": 0, "maximum": 100},
            "reasoning": {"type": "string"},
        },
        "required": ["score", "accuracy", "format_adherence", "reasoning"],
        "additionalProperties": False,
    }
)

_COMPARE_SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {
            "winner": {"type": "string", "enum": ["primary", "shadow", "tie"]},
            "primary_score": {"type": "number", "minimum": 0, "maximum": 100},
            "shadow_score": {"type": "number", "minimum": 0, "maximum": 100},
            "reasoning": {"type": "string"},
        },
        "required": ["winner", "primary_score", "shadow_score", "reasoning"],
        "additionalProperties": False,
    }
)

_JUDGE_TENANT = TenantId("eval")
_JUDGE_SESSION = SessionId("judge")


@dataclass(frozen=True, slots=True)
class JudgeResult:
    score: float
    dimensions: dict[str, float]
    reasoning: str
    cost_usd: float
    judge_route: RouteKey


@dataclass(frozen=True, slots=True)
class CompareResult:
    winner: str
    primary_score: float
    shadow_score: float
    reasoning: str
    cost_usd: float
    judge_route: RouteKey


class Judge:
    """Evaluates response quality by dogfooding the Lifecycle pipeline."""

    def __init__(
        self,
        lifecycle: "Lifecycle",
        judge_route_hint: str | None = None,
        background: "BackgroundLoop | None" = None,
    ) -> None:
        self._lifecycle = lifecycle
        self._judge_route_hint = judge_route_hint
        self._background = background

    async def grade(
        self,
        *,
        prompt: str,
        reference: str,
        response: str,
        workload: WorkloadClass,
    ) -> JudgeResult:
        """Grade a single response against a reference."""
        system_prompt = (
            "You are a strict judge evaluating AI response quality.\n"
            f"Workload type: {workload}\n"
            "Score the response 0-100 for accuracy, format adherence, "
            "and overall quality.\n"
            f"Reference answer: {reference}\n"
        )
        user_prompt = f"Response to evaluate:\n{response}"

        request = self._build_judge_request(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema=_JUDGE_SCHEMA,
            capability=Capability.JSON_MODE,
        )

        # T5-A: marshal to serving loop; fall back to direct call when no
        # background loop is wired (e.g. tests).
        if self._background is not None:
            result = await self._background.run_on_serving_loop(self._lifecycle.serve(request))
        else:
            result = await self._lifecycle.serve(request)
        cost = result.response.cost_usd
        raw_text = result.response.content.text_only().strip()

        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            log.critical("Judge JSON parse failed for grade. Raw: %.200s", raw_text)
            return JudgeResult(
                score=0.0,
                dimensions={"parse_error": 1.0},
                reasoning="Judge JSON parse error",
                cost_usd=cost,
                judge_route=result.response.served_route,
            )

        score = float(parsed.get("score", 0.0))
        accuracy = float(parsed.get("accuracy", 0.0))
        format_adherence = float(parsed.get("format_adherence", 0.0))
        reasoning = str(parsed.get("reasoning", ""))

        return JudgeResult(
            score=max(0.0, min(100.0, score)) / 100.0,
            dimensions={
                "accuracy": max(0.0, min(100.0, accuracy)) / 100.0,
                "format_adherence": max(0.0, min(100.0, format_adherence)) / 100.0,
            },
            reasoning=reasoning,
            cost_usd=cost,
            judge_route=result.response.served_route,
        )

    async def compare(
        self,
        *,
        prompt: str,
        primary_response: str,
        shadow_response: str,
        workload: WorkloadClass,
    ) -> CompareResult:
        """Compare primary and shadow responses."""
        system_prompt = (
            "You are a strict judge comparing two AI responses.\n"
            f"Workload type: {workload}\n"
            "Determine which response is better and score each 0-100.\n"
            "A tie is acceptable if both are equivalent.\n"
        )
        user_prompt = (
            f"Prompt: {prompt}\n\n"
            f"Primary response:\n{primary_response}\n\n"
            f"Shadow response:\n{shadow_response}\n"
        )

        request = self._build_judge_request(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema=_COMPARE_SCHEMA,
            capability=Capability.JSON_MODE,
        )

        # T5-A: marshal to serving loop; fall back to direct call when no
        # background loop is wired (e.g. tests).
        if self._background is not None:
            result = await self._background.run_on_serving_loop(self._lifecycle.serve(request))
        else:
            result = await self._lifecycle.serve(request)
        cost = result.response.cost_usd
        raw_text = result.response.content.text_only().strip()

        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            log.critical("Judge JSON parse failed for compare. Raw: %.200s", raw_text)
            return CompareResult(
                winner="tie",
                primary_score=0.0,
                shadow_score=0.0,
                reasoning="Judge JSON parse error",
                cost_usd=cost,
                judge_route=result.response.served_route,
            )

        winner = str(parsed.get("winner", "tie"))
        primary_score = float(parsed.get("primary_score", 0.0))
        shadow_score = float(parsed.get("shadow_score", 0.0))
        reasoning = str(parsed.get("reasoning", ""))

        return CompareResult(
            winner=winner,
            primary_score=max(0.0, min(100.0, primary_score)) / 100.0,
            shadow_score=max(0.0, min(100.0, shadow_score)) / 100.0,
            reasoning=reasoning,
            cost_usd=cost,
            judge_route=result.response.served_route,
        )

    def _build_judge_request(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: str,
        capability: Capability,
    ) -> CanonicalRequest:
        now = now_mono()
        request_id = RequestId(f"judge-{now}")
        requested_provider: ProviderName | None = None
        requested_model: ModelName | None = None
        if self._judge_route_hint is not None:
            try:
                requested_provider, requested_model = parse_route_key(
                    RouteKey(self._judge_route_hint)
                )
            except ValueError:
                log.warning("Invalid judge route hint: %s", self._judge_route_hint)

        return CanonicalRequest(
            id=request_id,
            tenant=_JUDGE_TENANT,
            session=_JUDGE_SESSION,
            received_at=now,
            deadline=now + duration(30.0),
            system=Content.text(system_prompt),
            messages=(Message(role="user", content=Content.text(user_prompt)),),
            tools=(),
            tool_choice=None,  # type: ignore[arg-type]
            response_format=ResponseFormatJsonSchema(
                name="judge_result",
                schema_json=schema,
                strict=True,
            ),
            sampling=SamplingParams(max_tokens=512, temperature=0.0),
            stream=False,
            requested_model=requested_model,
            requested_provider=requested_provider,
            workload=WorkloadClass.PROBE,
            capability_requirement=capability,
            bypass_cache=True,
            bypass_fast_path=True,
        )
