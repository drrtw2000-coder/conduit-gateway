"""Unit tests for effects/learning/capability_restore.py.

Targets the deterministic logic that was previously at 25% coverage:
probe building, success detection, exponential backoff, and the
schedule/restore decision paths. The lifecycle + BackgroundLoop are faked so
no real providers or threads are involved."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from effects.learning.capability_restore import _RESTORABLE_CAPS, CapabilityRestorer
from kernel.identity import RouteKey
from kernel.types import Capability


class _Resp:
    def __init__(self, text: str, finish: str = "stop", parts: tuple = ()) -> None:
        self.content = SimpleNamespace(text_only=lambda: text, parts=parts)
        self.finish_reason = finish


class _FakeLifecycle:
    def __init__(self, result=None, exc=None) -> None:
        self._result = result
        self._exc = exc
        self.calls = 0

    async def serve(self, request):
        self.calls += 1
        if self._exc is not None:
            raise self._exc
        if self._result is not None:
            return SimpleNamespace(response=self._result)
        return SimpleNamespace(response=_Resp("ok"))


class _FakeBackground:
    def __init__(self) -> None:
        self.submitted_count: int = 0
        self.submitted_names: list[str] = []

    def submit(self, coro, *, name: str) -> None:
        self.submitted_count += 1
        self.submitted_names.append(name)
        # Schedule so the coroutine is actually awaited (matches BackgroundLoop),
        # avoiding "coroutine never awaited" warnings under the test loop.
        try:
            asyncio.get_running_loop().create_task(coro)
        except RuntimeError:
            pass

    def run_on_serving_loop(self, coro):
        return coro  # immediately awaitable


class _FakeOverrides:
    def __init__(self, overrides_map: dict | None = None) -> None:
        self.granted: list[tuple[RouteKey, Capability]] = []
        self._map = overrides_map or {}

    async def grant(self, route_key: RouteKey, cap: Capability) -> None:
        self.granted.append((route_key, cap))

    def all(self):
        return self._map


class _FakeState:
    def __init__(self) -> None:
        self.applied: list[tuple[RouteKey, Capability]] = []
        self.registry = SimpleNamespace(apply_capability_override=self._apply)

    async def _apply(self, route_key: RouteKey, add: Capability) -> None:
        self.applied.append((route_key, add))

    def snapshot(self):
        return SimpleNamespace(routes=[])


def _make_restorer(lifecycle, overrides, state, background) -> CapabilityRestorer:
    return CapabilityRestorer(
        lifecycle=lifecycle,
        state=state,
        overrides=overrides,
        background=background,
        base_backoff_s=10.0,
        max_backoff_s=25.0,
        jitter_ratio=0.0,
    )


# ---------------------------------------------------------------------------
# probe construction
# ---------------------------------------------------------------------------


def test_restorable_caps_are_the_three_advanced_caps():
    assert set(_RESTORABLE_CAPS) == {Capability.JSON_SCHEMA, Capability.JSON_MODE, Capability.TOOLS}


@pytest.mark.parametrize("cap", [Capability.JSON_SCHEMA, Capability.JSON_MODE, Capability.TOOLS])
def test_build_probe_sets_provider_model_and_cap(cap):
    r = _make_restorer(_FakeLifecycle(), _FakeOverrides(), _FakeState(), _FakeBackground())
    req = r._build_probe(RouteKey("Groq/llama"), cap)
    assert req.requested_provider == "Groq"
    assert req.requested_model == "llama"
    assert req.capability_requirement == cap
    assert req.bypass_cache is True
    assert req.bypass_fast_path is True


def test_build_probe_unsupported_cap_raises():
    r = _make_restorer(_FakeLifecycle(), _FakeOverrides(), _FakeState(), _FakeBackground())
    with pytest.raises(ValueError):
        r._build_probe(RouteKey("Groq/llama"), Capability.STREAMING)


def test_build_probe_invalid_route_key_raises():
    r = _make_restorer(_FakeLifecycle(), _FakeOverrides(), _FakeState(), _FakeBackground())
    with pytest.raises(ValueError):
        r._build_probe(RouteKey("not-a-valid-key"), Capability.TOOLS)


# ---------------------------------------------------------------------------
# success detection
# ---------------------------------------------------------------------------


def test_probe_successful_json_schema_valid():
    r = _make_restorer(_FakeLifecycle(), _FakeOverrides(), _FakeState(), _FakeBackground())
    assert r._probe_successful(Capability.JSON_SCHEMA, _Resp('{"result":"ok"}')) is True


def test_probe_successful_json_schema_invalid():
    r = _make_restorer(_FakeLifecycle(), _FakeOverrides(), _FakeState(), _FakeBackground())
    assert r._probe_successful(Capability.JSON_SCHEMA, _Resp("not json")) is False


def test_probe_successful_json_mode_valid():
    r = _make_restorer(_FakeLifecycle(), _FakeOverrides(), _FakeState(), _FakeBackground())
    assert r._probe_successful(Capability.JSON_MODE, _Resp('{"x":1}')) is True


def test_probe_successful_json_mode_invalid():
    r = _make_restorer(_FakeLifecycle(), _FakeOverrides(), _FakeState(), _FakeBackground())
    assert r._probe_successful(Capability.JSON_MODE, _Resp("plain text")) is False


def test_probe_successful_tools_via_finish_reason():
    r = _make_restorer(_FakeLifecycle(), _FakeOverrides(), _FakeState(), _FakeBackground())
    assert r._probe_successful(Capability.TOOLS, _Resp("ok", finish="tool_calls")) is True


def test_probe_successful_tools_via_tool_use_part():
    from kernel.types import ToolUsePart

    r = _make_restorer(_FakeLifecycle(), _FakeOverrides(), _FakeState(), _FakeBackground())
    resp = _Resp("ok", parts=(ToolUsePart(id="1", name="echo", arguments="{}"),))
    assert r._probe_successful(Capability.TOOLS, resp) is True


def test_probe_successful_empty_text_is_false():
    r = _make_restorer(_FakeLifecycle(), _FakeOverrides(), _FakeState(), _FakeBackground())
    assert r._probe_successful(Capability.JSON_MODE, _Resp("")) is False


# ---------------------------------------------------------------------------
# backoff
# ---------------------------------------------------------------------------


def test_backoff_grows_exponentially_and_caps():
    from kernel.clock import now_mono

    r = _make_restorer(_FakeLifecycle(), _FakeOverrides(), _FakeState(), _FakeBackground())
    key = RouteKey("Groq/llama")
    cap = Capability.TOOLS

    now0 = float(now_mono())
    r._backoff(key, cap)
    assert r._failures[(key, cap)] == 1
    assert r._schedule[key][cap] == pytest.approx(now0 + 10.0, abs=1.0)

    now1 = float(now_mono())
    r._backoff(key, cap)
    assert r._failures[(key, cap)] == 2
    assert r._schedule[key][cap] == pytest.approx(now1 + 20.0, abs=1.0)

    now2 = float(now_mono())
    r._backoff(key, cap)
    assert r._failures[(key, cap)] == 3
    # Third backoff would be 40 but is capped at max_backoff_s=25.
    assert r._schedule[key][cap] == pytest.approx(now2 + 25.0, abs=1.0)


# ---------------------------------------------------------------------------
# probe-and-restore decision paths
# ---------------------------------------------------------------------------


async def test_probe_success_grants_and_clears_schedule():
    lifecycle = _FakeLifecycle(_Resp('{"result":"ok"}'))
    overrides = _FakeOverrides()
    state = _FakeState()
    background = _FakeBackground()
    r = _make_restorer(lifecycle, overrides, state, background)
    key = RouteKey("Groq/llama")
    cap = Capability.JSON_SCHEMA
    r._schedule[key] = {cap: 1234.0}  # pretend a backoff was pending

    await r._probe_and_maybe_restore(key, cap, "JSON_SCHEMA")

    assert (key, cap) in overrides.granted
    assert (key, cap) in state.applied
    assert key not in r._schedule  # cleared on success


async def test_probe_failure_backs_off():
    lifecycle = _FakeLifecycle(_Resp("not json"))
    overrides = _FakeOverrides()
    state = _FakeState()
    background = _FakeBackground()
    r = _make_restorer(lifecycle, overrides, state, background)
    key = RouteKey("Groq/llama")
    cap = Capability.JSON_SCHEMA

    await r._probe_and_maybe_restore(key, cap, "JSON_SCHEMA")

    assert overrides.granted == []
    assert key in r._schedule and cap in r._schedule[key]


async def test_probe_exception_backs_off():
    lifecycle = _FakeLifecycle(exc=RuntimeError("upstream down"))
    overrides = _FakeOverrides()
    state = _FakeState()
    background = _FakeBackground()
    r = _make_restorer(lifecycle, overrides, state, background)
    key = RouteKey("Groq/llama")
    cap = Capability.TOOLS

    await r._probe_and_maybe_restore(key, cap, "TOOLS")

    assert overrides.granted == []
    assert key in r._schedule and cap in r._schedule[key]


# ---------------------------------------------------------------------------
# _check scheduling
# ---------------------------------------------------------------------------


async def test_check_schedules_probe_only_for_revoked_cap():
    key = RouteKey("Groq/llama")
    # Only TOOLS is revoked.
    revoked = SimpleNamespace(remove=SimpleNamespace(value=Capability.TOOLS.value))
    overrides = _FakeOverrides(overrides_map={key: revoked})
    state = SimpleNamespace(
        bus=SimpleNamespace(
            snapshot=lambda: SimpleNamespace(
                routes=[
                    SimpleNamespace(
                        route=SimpleNamespace(
                            key=key,
                            # _check() gates every route through
                            # should_probe_capabilities(), which reads
                            # route.capabilities (CHAT required to probe) and
                            # route.model (media generators are skipped).
                            model="llama-3.1-8b",
                            capabilities={Capability.CHAT, Capability.TOOLS},
                        ),
                    )
                ]
            )
        )
    )
    background = _FakeBackground()
    r = _make_restorer(_FakeLifecycle(), overrides, state, background)

    await r._check()

    # Exactly one probe submitted: the revoked TOOLS capability.
    assert background.submitted_count == 1
    assert "TOOLS" in background.submitted_names[0]
