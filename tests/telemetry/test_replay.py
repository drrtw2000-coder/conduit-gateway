from __future__ import annotations

import json
from pathlib import Path

from brain.scoring.features import FeatureVector
from kernel.clock import now_wall
from kernel.identity import RequestId, RouteKey
from kernel.types import WorkloadClass
from telemetry.replay import ReplayRecord, ReplaySink


def test_replay_sink_flushes_feature_vector_snapshot(tmp_path: Path) -> None:
    path = tmp_path / "replay.jsonl"
    sink = ReplaySink(capacity=10, flush_path=path, flush_interval_s=60.0)

    sink.push(
        ReplayRecord(
            request_id=RequestId("01J0TEST000000000000000002"),
            ts=now_wall(),
            workload=WorkloadClass.CHAT,
            winning_route=RouteKey("OpenAI/gpt-4o"),
            winning_score=1.25,
            winning_features=FeatureVector(1.0, 0.5, -0.25, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            alternatives=((RouteKey("Anthropic/claude"), 0.75),),
            state_version=7,
        )
    )
    sink.flush()

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["winning_route"] == "OpenAI/gpt-4o"
    assert payload["winning_features"]["quality"] == 1.0
    assert payload["alternatives"] == [{"route": "Anthropic/claude", "score": 0.75}]
    assert payload["state_version"] == 7
