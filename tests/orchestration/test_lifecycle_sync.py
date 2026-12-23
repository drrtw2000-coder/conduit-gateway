"""
Integration tests for the sync serving path.
"""

import pytest

from kernel.errors import ClassifiedError, ErrorClass
from kernel.types import NormalizedChunk
from tests.orchestration.fakes import _Script
from tests.orchestration.harness import make_request, make_route


async def test_simple_success(harness):
    fake = harness.fake_adapter
    route = make_route("A", "m1")
    fake.script(
        route.key,
        _Script(
            chunks=[
                NormalizedChunk(
                    content_delta="hello",
                    finish_reason="stop",
                    prompt_tokens=10,
                    completion_tokens=5,
                )
            ]
        ),
    )
    harness.add_route(route)
    result = await harness.lifecycle.serve(make_request("hi"))
    assert result.response.content.text_only() == "hello"
    assert len(result.attempts) == 1
    assert result.attempts[0].succeeded
    assert result.attempts[0].role == "solo"


async def test_primary_fails_hedge_wins(harness):
    fake = harness.fake_adapter
    primary = make_route("A", "m1", latency_ewma=0.1)
    hedge = make_route("B", "m2", latency_ewma=0.1)
    harness.add_route(primary)
    harness.add_route(hedge)

    fake.script(
        primary.key,
        _Script(
            error=ClassifiedError(ErrorClass.UPSTREAM_5XX, "boom"),
        ),
    )
    fake.script(
        hedge.key,
        _Script(
            chunks=[
                NormalizedChunk(
                    content_delta="hedge won",
                    finish_reason="stop",
                )
            ]
        ),
    )

    result = await harness.lifecycle.serve(make_request("hi"))
    assert result.response.content.text_only() == "hedge won"
    # Two attempts recorded: primary fail + hedge success
    assert len(result.attempts) == 2
    assert result.attempts[0].succeeded is False
    assert result.attempts[1].succeeded is True
    assert result.attempts[1].role == "hedge"


async def test_cascade_falls_through(harness):
    """Cascade on heterogeneous degradation plans."""
    from kernel.types import Capability

    primary = make_route("A", "m1", caps=Capability.CHAT)  # no JSON
    fallback = make_route("B", "m2", caps=Capability.CHAT | Capability.JSON_MODE)
    harness.add_route(primary)
    harness.add_route(fallback)

    # Primary returns broken JSON; cascade should move to fallback.
    fake = harness.fake_adapter
    fake.script(
        primary.key,
        _Script(
            chunks=[
                NormalizedChunk(
                    content_delta="not json",
                    finish_reason="stop",
                )
            ]
        ),
    )
    fake.script(
        fallback.key,
        _Script(
            chunks=[
                NormalizedChunk(
                    content_delta='{"answer": "ok"}',
                    finish_reason="stop",
                )
            ]
        ),
    )

    req = make_request("get json", json_object=True)
    result = await harness.lifecycle.serve(req)
    assert "ok" in result.response.content.text_only()


async def test_cache_hit_returns_immediately(harness):
    # Two requests with same content + temperature 0 -> second is cache hit
    # Content must be >= 16 chars (_MIN_CONTENT_BYTES) to be cache-eligible
    harness.add_route(make_route("A", "m1"))
    fake = harness.fake_adapter
    route_key = make_route("A", "m1").key
    fake.script(
        route_key,
        _Script(
            chunks=[
                NormalizedChunk(
                    content_delta="this is long enough to cache",
                    finish_reason="stop",
                    prompt_tokens=10,
                    completion_tokens=5,
                )
            ]
        ),
    )
    r1 = await harness.lifecycle.serve(make_request("same", temperature=0.0))
    r2 = await harness.lifecycle.serve(make_request("same", temperature=0.0))
    assert r1.cache_hit is False
    assert r2.cache_hit is True
    assert fake.calls_for(route_key) == 1


async def test_emit_outcome_updates_state(harness):
    harness.add_route(make_route("A", "m1"))
    fake = harness.fake_adapter
    fake.script(
        make_route("A", "m1").key,
        _Script(
            chunks=[
                NormalizedChunk(
                    content_delta="ok",
                    finish_reason="stop",
                    prompt_tokens=10,
                    completion_tokens=2,
                )
            ]
        ),
    )
    await harness.lifecycle.serve(make_request("hi"))
    snap = harness.state.bus.snapshot()
    rs = next(r.state for r in snap.routes if r.route.provider == "A")
    assert rs.success_posterior.alpha > 2.0  # bumped from prior


async def test_explicit_pin_bypasses_availability_filtering(harness):
    from dataclasses import replace

    from kernel.identity import ModelName, ProviderName

    route_a = make_route("A", "m1")
    route_b = make_route("B", "m2")
    harness.add_route(route_a)
    harness.add_route(route_b)

    fake = harness.fake_adapter
    fake.script(
        route_a.key,
        _Script(
            chunks=[
                NormalizedChunk(
                    content_delta="explicit pin success",
                    finish_reason="stop",
                )
            ]
        ),
    )

    harness.state.budgets.set_enabled(ProviderName("A"), False)
    assert harness.state.budgets.availability(ProviderName("A")) == 0.0

    req = make_request("hi")
    req = replace(req, requested_provider=ProviderName("A"), requested_model=ModelName("m1"))

    from kernel.errors import GatewayError

    with pytest.raises(GatewayError) as exc_info:
        await harness.lifecycle.serve(req)
    assert exc_info.value.status == 403
    assert "provider_blocked" in str(exc_info.value)
