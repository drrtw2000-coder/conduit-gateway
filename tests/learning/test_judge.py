"""Tests for Judge."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from effects.learning.judge import CompareResult, Judge, JudgeResult
from kernel.types import WorkloadClass


@pytest.mark.asyncio
async def test_judge_grade_parses_response() -> None:
    """Judge uses Lifecycle.serve() and WorkloadClass.PROBE."""
    from kernel.clock import now_wall
    from kernel.identity import RouteKey
    from kernel.types import Content, NormalizedResponse
    from orchestration.results import Result

    mock_lifecycle = AsyncMock()
    mock_lifecycle.serve.return_value = Result(
        request_id="test",
        tenant="eval",
        workload=WorkloadClass.PROBE,
        response=NormalizedResponse(
            content=Content.text(
                json.dumps(
                    {"score": 85, "accuracy": 90, "format_adherence": 80, "reasoning": "good"}
                )
            ),
            finish_reason="stop",
            prompt_tokens=50,
            completion_tokens=30,
            served_route=RouteKey("judge"),
            served_at=now_wall(),
            latency_s=0.5,
            cost_usd=0.001,
        ),
        attempts=(),
        cache_hit=False,
        served_at=now_wall(),
        total_latency_s=0.6,
    )

    judge = Judge(lifecycle=mock_lifecycle)  # type: ignore[arg-type]
    result = await judge.grade(
        prompt="test prompt",
        reference="test reference",
        response="test response",
        workload=WorkloadClass.CHAT,
    )

    assert isinstance(result, JudgeResult)
    assert result.score == 0.85
    assert result.dimensions["accuracy"] == 0.90
    assert result.dimensions["format_adherence"] == 0.80
    assert result.cost_usd == 0.001

    # Verify judge request used PROBE
    call_args = mock_lifecycle.serve.call_args[0][0]
    assert call_args.workload == WorkloadClass.PROBE


@pytest.mark.asyncio
async def test_judge_invalid_json_returns_zero() -> None:
    """Invalid judge output returns score 0.0."""
    from kernel.clock import now_wall
    from kernel.identity import RouteKey
    from kernel.types import Content, NormalizedResponse
    from orchestration.results import Result

    mock_lifecycle = AsyncMock()
    mock_lifecycle.serve.return_value = Result(
        request_id="test",
        tenant="eval",
        workload=WorkloadClass.PROBE,
        response=NormalizedResponse(
            content=Content.text("not valid json"),
            finish_reason="stop",
            prompt_tokens=50,
            completion_tokens=30,
            served_route=RouteKey("judge"),
            served_at=now_wall(),
            latency_s=0.5,
            cost_usd=0.002,
        ),
        attempts=(),
        cache_hit=False,
        served_at=now_wall(),
        total_latency_s=0.6,
    )

    judge = Judge(lifecycle=mock_lifecycle)  # type: ignore[arg-type]
    result = await judge.grade(
        prompt="test",
        reference="test",
        response="bad",
        workload=WorkloadClass.CHAT,
    )

    assert result.score == 0.0
    assert "parse_error" in result.dimensions
    assert result.cost_usd == 0.002


@pytest.mark.asyncio
async def test_judge_compare_parses_response() -> None:
    """Judge.compare returns valid CompareResult."""
    from kernel.clock import now_wall
    from kernel.identity import RouteKey
    from kernel.types import Content, NormalizedResponse
    from orchestration.results import Result

    mock_lifecycle = AsyncMock()
    mock_lifecycle.serve.return_value = Result(
        request_id="test",
        tenant="eval",
        workload=WorkloadClass.PROBE,
        response=NormalizedResponse(
            content=Content.text(
                json.dumps(
                    {
                        "winner": "primary",
                        "primary_score": 85,
                        "shadow_score": 70,
                        "reasoning": "primary better",
                    }
                )
            ),
            finish_reason="stop",
            prompt_tokens=50,
            completion_tokens=30,
            served_route=RouteKey("judge"),
            served_at=now_wall(),
            latency_s=0.5,
            cost_usd=0.003,
        ),
        attempts=(),
        cache_hit=False,
        served_at=now_wall(),
        total_latency_s=0.6,
    )

    judge = Judge(lifecycle=mock_lifecycle)  # type: ignore[arg-type]
    result = await judge.compare(
        prompt="test",
        primary_response="primary",
        shadow_response="shadow",
        workload=WorkloadClass.CHAT,
    )

    assert isinstance(result, CompareResult)
    assert result.winner == "primary"
    assert result.primary_score == 0.85
    assert result.shadow_score == 0.70
    assert result.cost_usd == 0.003


@pytest.mark.asyncio
async def test_judge_uses_json_schema() -> None:
    """Judge request uses JSON schema response format."""
    mock_lifecycle = AsyncMock()
    from kernel.clock import now_wall
    from kernel.identity import RouteKey
    from kernel.types import Content, NormalizedResponse
    from orchestration.results import Result

    mock_lifecycle.serve.return_value = Result(
        request_id="test",
        tenant="eval",
        workload=WorkloadClass.PROBE,
        response=NormalizedResponse(
            content=Content.text(
                '{"score": 50, "accuracy": 50, "format_adherence": 50, "reasoning": "ok"}'
            ),
            finish_reason="stop",
            prompt_tokens=50,
            completion_tokens=30,
            served_route=RouteKey("judge"),
            served_at=now_wall(),
            latency_s=0.5,
            cost_usd=0.001,
        ),
        attempts=(),
        cache_hit=False,
        served_at=now_wall(),
        total_latency_s=0.6,
    )

    judge = Judge(lifecycle=mock_lifecycle)  # type: ignore[arg-type]
    await judge.grade(prompt="p", reference="r", response="r", workload=WorkloadClass.CHAT)

    request = mock_lifecycle.serve.call_args[0][0]
    from kernel.types import ResponseFormatJsonSchema

    assert isinstance(request.response_format, ResponseFormatJsonSchema)
    assert request.response_format.name == "judge_result"
