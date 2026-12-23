from __future__ import annotations

import asyncio
import logging
import os
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orjson

from brain.scoring.features import FeatureVector
from kernel.clock import WallTime
from kernel.concurrency import RingBuffer
from kernel.identity import RequestId, RouteKey
from kernel.types import WorkloadClass

__all__ = ["ReplayRecord", "ReplaySink"]

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ReplayRecord:
    request_id: RequestId
    ts: WallTime
    workload: WorkloadClass
    winning_route: RouteKey
    winning_score: float
    winning_features: FeatureVector
    alternatives: tuple[tuple[RouteKey, float], ...]
    state_version: int


class ReplaySink:
    def __init__(
        self,
        capacity: int = 10_000,
        *,
        flush_path: Path = Path("data/replay.jsonl"),
        flush_interval_s: float = 5.0,
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        if flush_interval_s <= 0:
            raise ValueError("flush_interval_s must be > 0")
        self._ring = RingBuffer[ReplayRecord](capacity)
        self._flush_path = flush_path
        self._flush_interval_s = flush_interval_s
        self._flush_path.parent.mkdir(parents=True, exist_ok=True)
        self._task: asyncio.Task[None] | None = None
        self._flushed_total = 0

    def push(self, record: ReplayRecord) -> None:
        self._ring.push(record)

    async def run(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._flush_loop(), name="replay-flush")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        self.flush()

    def flush(self) -> None:
        records = self._ring.snapshot()
        if not records:
            return
        total = self._ring.total_written
        first_index = max(0, total - len(records))
        start = max(0, self._flushed_total - first_index)
        tail = records[start:]
        if not tail:
            self._flushed_total = total
            return
        self._write_batch(tail, total)

    def _write_batch(self, tail: list[ReplayRecord], new_flushed_total: int) -> None:
        try:
            with self._flush_path.open("a", encoding="utf-8") as f:
                for record in tail:
                    # Use orjson for 5-10x faster serialization in the background thread
                    f.write(orjson.dumps(self._payload(record)).decode("utf-8") + "\n")
                f.flush()
                with suppress(OSError):
                    os.fsync(f.fileno())
        except Exception:
            log.debug("replay: flush failed", exc_info=True)
            log.exception("Failed to flush replay sink")
            return
        self._flushed_total = new_flushed_total

    async def _flush_loop(self) -> None:
        while True:
            await asyncio.sleep(self._flush_interval_s)
            # Snapshot memory in loop, write to disk in thread
            records = self._ring.snapshot()
            if not records:
                continue
            total = self._ring.total_written
            first_index = max(0, total - len(records))
            start = max(0, self._flushed_total - first_index)
            tail = records[start:]
            if not tail:
                self._flushed_total = total
                continue
            await asyncio.to_thread(self._write_batch, tail, total)

    @staticmethod
    def _payload(record: ReplayRecord) -> dict[str, object]:
        features: Any = record.winning_features
        if hasattr(features, "_asdict"):
            feature_payload: object = features._asdict()
        else:
            feature_payload = dict(features)
        return {
            "request_id": str(record.request_id),
            "ts": record.ts,
            "workload": record.workload.value,
            "winning_route": str(record.winning_route),
            "winning_score": record.winning_score,
            "winning_features": feature_payload,
            "alternatives": [
                {"route": str(route), "score": score} for route, score in record.alternatives
            ],
            "state_version": record.state_version,
        }
