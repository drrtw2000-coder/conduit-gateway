"""
Performance budget tests for orchestration.
"""

import time

import pytest

from kernel.types import NormalizedChunk
from tests.orchestration.fakes import _Script
from tests.orchestration.harness import make_request, make_route


@pytest.mark.benchmark
async def test_sync_overhead_under_3ms(harness):
    harness.add_route(make_route("A", "m1"))
    harness.fake_adapter.script(
        make_route("A", "m1").key,
        _Script(
            chunks=[
                NormalizedChunk(content_delta="ok", finish_reason="stop"),
            ]
        ),
    )
    # Warm
    await harness.lifecycle.serve(make_request("test"))
    # Measure
    iterations = 1000
    durations = []
    for i in range(iterations):
        harness.fake_adapter.script(
            make_route("A", "m1").key,
            _Script(
                chunks=[
                    NormalizedChunk(content_delta=f"r{i}", finish_reason="stop"),
                ]
            ),
        )
        t0 = time.perf_counter_ns()
        await harness.lifecycle.serve(make_request(f"unique-{i}"))
        durations.append((time.perf_counter_ns() - t0) / 1_000_000)
    durations.sort()
    p99 = durations[int(0.99 * len(durations))]
    assert p99 < 3.0, f"sync overhead p99={p99:.2f}ms"


@pytest.mark.benchmark
async def test_stream_first_chunk_under_5ms(harness):
    harness.add_route(make_route("A", "m1"))
    iterations = 200
    durations = []
    for i in range(iterations):
        harness.fake_adapter.script(
            make_route("A", "m1").key,
            _Script(
                chunks=[
                    NormalizedChunk(content_delta=f"r{i}"),
                    NormalizedChunk(finish_reason="stop"),
                ]
            ),
        )
        t0 = time.perf_counter_ns()
        result = await harness.lifecycle.serve_stream(make_request(f"unique-{i}", stream=True))
        async for _ in result.chunks:
            break  # measure to first chunk
        durations.append((time.perf_counter_ns() - t0) / 1_000_000)
        # Drain remaining
        async for _ in result.chunks:
            pass
    durations.sort()
    p99 = durations[int(0.99 * len(durations))]
    assert p99 < 5.0, f"first-chunk p99={p99:.2f}ms"
