import asyncio
import time

import pytest
from hypothesis import given
from hypothesis import strategies as st

from kernel.clock import duration, now_mono
from kernel.errors import ErrorClass
from kernel.identity import RouteKey
from kernel.types import CircuitState
from state.circuits import InMemoryCircuitRegistry


@pytest.fixture
def reg():
    return InMemoryCircuitRegistry()


def test_default_status_is_closed(reg):
    assert reg.status(RouteKey("Groq/llama")).state == CircuitState.CLOSED


def test_success_on_unknown_route_is_noop(reg):
    reg.record_success(RouteKey("Groq/llama"), now_mono())
    assert reg.status(RouteKey("Groq/llama")).state == CircuitState.CLOSED


def test_failure_opens_circuit(reg):
    k = RouteKey("Groq/llama")
    reg.record_failure(k, ErrorClass.RATE_LIMITED, now_mono(), None)
    s = reg.status(k)
    assert s.state == CircuitState.OPEN
    assert s.consecutive_opens == 1
    assert s.reason == "rate_limited"


def test_capability_mismatch_does_not_open(reg):
    k = RouteKey("Groq/llama")
    reg.record_failure(k, ErrorClass.CONTEXT_OVERFLOW, now_mono(), None)
    assert reg.status(k).state == CircuitState.CLOSED


def test_consecutive_failures_extend_cooldown(reg):
    k = RouteKey("Groq/llama")
    reg.record_failure(k, ErrorClass.UPSTREAM_5XX, now_mono(), None)
    first = reg.status(k).open_until
    reg.record_failure(k, ErrorClass.UPSTREAM_5XX, now_mono(), None)
    second = reg.status(k).open_until
    assert second > first


def test_open_to_half_open_after_cooldown(reg):
    k = RouteKey("Groq/llama")
    reg.record_failure(k, ErrorClass.TIMEOUT, now_mono(), duration(0.5))
    time.sleep(1.2)
    assert reg.status(k).state == CircuitState.HALF_OPEN


def test_probe_attempt_atomic(reg):
    k = RouteKey("Groq/llama")
    reg.record_failure(k, ErrorClass.TIMEOUT, now_mono(), duration(0.5))
    time.sleep(1.2)
    assert reg.probe_attempt(k, now_mono()) is True
    assert reg.probe_attempt(k, now_mono()) is False


def test_success_closes_and_resets(reg):
    k = RouteKey("Groq/llama")
    reg.record_failure(k, ErrorClass.TIMEOUT, now_mono(), duration(0.01))
    reg.record_success(k, now_mono())
    s = reg.status(k)
    assert s.state == CircuitState.CLOSED
    assert s.consecutive_opens == 0


def test_force_open_overrides(reg):
    k = RouteKey("Groq/llama")
    reg.force_open(k, duration(60.0), "manual")
    assert reg.status(k).state == CircuitState.OPEN
    assert reg.status(k).reason == "manual"


def test_force_close_overrides(reg):
    k = RouteKey("Groq/llama")
    reg.record_failure(k, ErrorClass.AUTH_INVALID, now_mono(), None)
    reg.force_close(k)
    assert reg.status(k).state == CircuitState.CLOSED


async def test_subscribe_receives_events(reg):
    k = RouteKey("Groq/llama")
    events: list = []

    async def listen():
        async for evt in reg.subscribe():
            events.append(evt)
            if len(events) >= 2:
                return

    task = asyncio.create_task(listen())
    await asyncio.sleep(0.01)
    reg.record_failure(k, ErrorClass.RATE_LIMITED, now_mono(), None)
    reg.record_success(k, now_mono())
    await asyncio.wait_for(task, timeout=1.0)
    assert len(events) == 2


@given(st.lists(st.sampled_from(list(ErrorClass)), min_size=1, max_size=20))
def test_state_machine_property_no_crash(errs: list[ErrorClass]):
    reg = InMemoryCircuitRegistry()
    k = RouteKey("p/m")
    for e in errs:
        reg.record_failure(k, e, now_mono(), None)
    status = reg.status(k)
    assert status.state in (CircuitState.CLOSED, CircuitState.OPEN, CircuitState.HALF_OPEN)
