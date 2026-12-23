import time

from kernel.types import NormalizedChunk
from tests.orchestration.fakes import _Script
from tests.orchestration.harness import make_request, make_route


async def test_local_profile_fixture(harness):
    route = make_route("A", "m1")
    harness.add_route(route)
    harness.fake_adapter.script(
        route.key, _Script(chunks=[NormalizedChunk(content_delta="warm", finish_reason="stop")])
    )
    await harness.lifecycle.serve(make_request("warm"))
    durations = []
    for i in range(1000):
        harness.fake_adapter.script(
            route.key,
            _Script(chunks=[NormalizedChunk(content_delta=f"r{i}", finish_reason="stop")]),
        )
        t0 = time.perf_counter_ns()
        await harness.lifecycle.serve(make_request(f"unique-{i}"))
        durations.append((time.perf_counter_ns() - t0) / 1_000_000)
    durations.sort()
    print(
        "p99", durations[int(0.99 * len(durations))], "max", max(durations), "sum", sum(durations)
    )
    print(durations[-10:])
