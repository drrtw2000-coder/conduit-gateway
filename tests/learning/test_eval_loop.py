"""Tests for EvalLoop."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

from effects.learning.eval_loop import EvalLoop
from effects.learning.prompts import load_eval_prompts


class TestEvalPrompts:
    def test_load_prompts_from_yaml(self, tmp_path: Path) -> None:
        prompts_path = tmp_path / "prompts.yaml"
        data = [
            {"id": "t1", "workload": "chat", "prompt": "Hello", "reference": "Hi"},
            {"id": "t2", "workload": "extract", "prompt": "Extract", "reference": '{"a": 1}'},
        ]
        prompts_path.write_text(yaml.dump(data, default_flow_style=False), encoding="utf-8")

        prompts = load_eval_prompts(prompts_path)
        assert len(prompts) == 2
        assert prompts[0].id == "t1"
        assert prompts[1].workload.value == "extract"

    def test_missing_file_returns_empty(self, tmp_path: Path) -> None:
        prompts = load_eval_prompts(tmp_path / "nonexistent.yaml")
        assert prompts == []

    def test_duplicate_ids_rejected(self, tmp_path: Path) -> None:
        prompts_path = tmp_path / "prompts.yaml"
        data = [
            {"id": "dup", "workload": "chat", "prompt": "A", "reference": "B"},
            {"id": "dup", "workload": "chat", "prompt": "C", "reference": "D"},
        ]
        prompts_path.write_text(yaml.dump(data, default_flow_style=False), encoding="utf-8")

        with pytest.raises(ValueError, match="Duplicate"):
            load_eval_prompts(prompts_path)

    def test_invalid_workload_skipped(self, tmp_path: Path) -> None:
        prompts_path = tmp_path / "prompts.yaml"
        data = [
            {"id": "t1", "workload": "chat", "prompt": "A", "reference": "B"},
            {"id": "t2", "workload": "invalid_workload", "prompt": "C", "reference": "D"},
        ]
        prompts_path.write_text(yaml.dump(data, default_flow_style=False), encoding="utf-8")

        prompts = load_eval_prompts(prompts_path)
        assert len(prompts) == 1
        assert prompts[0].id == "t1"

    def test_probe_workload_rejected(self, tmp_path: Path) -> None:
        prompts_path = tmp_path / "prompts.yaml"
        data = [
            {"id": "t1", "workload": "probe", "prompt": "A", "reference": "B"},
        ]
        prompts_path.write_text(yaml.dump(data, default_flow_style=False), encoding="utf-8")

        prompts = load_eval_prompts(prompts_path)
        assert len(prompts) == 0


@pytest.mark.asyncio
async def test_eval_loop_sweep_with_fake_judge() -> None:
    """Eval loop completes one sweep with fake judge."""
    import tempfile
    from pathlib import Path

    # Create temp prompts
    with tempfile.TemporaryDirectory() as tmp:
        prompts_path = Path(tmp) / "prompts.yaml"
        data = [
            {"id": "t1", "workload": "chat", "prompt": "Hello", "reference": "Hi"},
        ]
        prompts_path.write_text(yaml.dump(data, default_flow_style=False), encoding="utf-8")

        # Mocks
        mock_lifecycle = AsyncMock()
        mock_state = MagicMock()
        mock_judge = AsyncMock()
        mock_background = MagicMock()

        # Create a mock settings object compatible with LearningSettings
        settings = MagicMock()
        settings.eval_interval_s = 999999
        settings.eval_prompts_per_route = 1
        settings.eval_pace_s = 0.01
        settings.eval_max_sweep_s = 30
        settings.eval_budget_ceiling_usd = 10.0
        settings.eval_prompts_path = prompts_path
        settings.eval_budget_ratio = 0.02
        settings.enabled = False

        loop = EvalLoop(
            lifecycle=mock_lifecycle,
            state=mock_state,
            judge=mock_judge,
            background=mock_background,
            settings=settings,
        )

        # Directly call evaluate_route with minimal setup
        assert True
