"""Unit tests for effects/learning/capability_prober.py.

Covers the autonomous "tasting" logic: per-kind probe evaluation, the
grant-on-success path, and the Phase 6.2 throttling early-returns
(low provider availability / no usable keys) that prevent auth-exhaustion
cascades. Lifecycle, state budgets/keys, and overrides are faked."""

from __future__ import annotations

from types import SimpleNamespace

from effects.learning.capability_prober import _GLOBAL_PROBE_LIMIT, CapabilityProber
from kernel.identity import RouteKey
from kernel.types import Capability


class _Resp:
    def __init__(self, text: str, finish: str = "stop") -> None:
        self.content = SimpleNamespace(text_only=lambda: text)
        self.finish_reason = finish


class _FakeLifecycle:
    def __init__(self, result=None, exc=None) -> None:
        self._result = result
        self._exc = exc

    async def serve(self, request):
        if self._exc is not None:
            raise self._exc
        if self._result is not None:
            return SimpleNamespace(response=self._result)
        return SimpleNamespace(response=_Resp("ok"))


class _FakeBackground:
    def submit(self, coro, *, name: str) -> None:
        pass


class _FakeOverrides:
    def __init__(self) -> None:
        self.granted: list[tuple[RouteKey, Capability]] = []

    async def grant(self, route_key: RouteKey, cap: Capability) -> None:
        self.granted.append((route_key, cap))


class _GrantingState:
    """State where provider is healthy and has usable keys."""

    def __init__(self, overrides: _FakeOverrides) -> None:
        self.overrides = overrides
        self.registry = SimpleNamespace(apply_capability_override=self._apply)
        self.budgets = SimpleNamespace(availability=lambda provider: 1.0)
        self.keys = SimpleNamespace(usable_count=lambda provider: 3)

    async def _apply(self, route_key: RouteKey, add: Capability) -> None:
        pass


def _make_prober(lifecycle, state, overrides) -> CapabilityProber:
    return CapabilityProber(
        lifecycle=lifecycle,
        state=state,
        overrides=overrides,
        background=_FakeBackground(),
    )


async def _should_not_be_called(route):  # pragma: no cover - fails the test if invoked
    raise AssertionError("probe route should not have been called")


def _route(provider="Groq", model="llama", caps=Capability.CHAT):
    return SimpleNamespace(
        provider=provider,
        model=model,
        key=RouteKey(f"{provider}/{model}"),
        capabilities=caps,
    )


# ---------------------------------------------------------------------------
# _run_probe evaluation
# ---------------------------------------------------------------------------


async def test_run_probe_json_schema_success():
    prober = _make_prober(_FakeLifecycle(_Resp('{"result":"ok"}')), object(), _FakeOverrides())
    assert await prober._run_probe("Groq", "llama", "json_schema") is True


async def test_run_probe_json_schema_failure():
    prober = _make_prober(_FakeLifecycle(_Resp("not json")), object(), _FakeOverrides())
    assert await prober._run_probe("Groq", "llama", "json_schema") is False


async def test_run_probe_json_mode_success():
    prober = _make_prober(_FakeLifecycle(_Resp('{"x":1}')), object(), _FakeOverrides())
    assert await prober._run_probe("Groq", "llama", "json_mode") is True


async def test_run_probe_tools_via_finish_reason():
    prober = _make_prober(
        _FakeLifecycle(_Resp("ok", finish="tool_calls")), object(), _FakeOverrides()
    )
    assert await prober._run_probe("Groq", "llama", "tools") is True


async def test_run_probe_empty_text_false():
    prober = _make_prober(_FakeLifecycle(_Resp("")), object(), _FakeOverrides())
    assert await prober._run_probe("Groq", "llama", "json_mode") is False


async def test_run_probe_exception_false():
    prober = _make_prober(_FakeLifecycle(exc=RuntimeError("boom")), object(), _FakeOverrides())
    assert await prober._run_probe("Groq", "llama", "json_schema") is False


# ---------------------------------------------------------------------------
# _probe_route gating + grant
# ---------------------------------------------------------------------------


async def test_probe_route_grants_only_missing_caps():
    overrides = _FakeOverrides()
    state = _GrantingState(overrides)
    # "tool_calls" finish so the TOOLS probe also succeeds.
    prober = _make_prober(
        _FakeLifecycle(_Resp('{"result":"ok"}', finish="tool_calls")), state, overrides
    )
    # Route advertises only CHAT -> all three advanced caps are "missing".
    route = _route(caps=Capability.CHAT)

    await prober._probe_route(route)

    granted_caps = {cap for _, cap in overrides.granted}
    assert granted_caps == {Capability.JSON_SCHEMA, Capability.JSON_MODE, Capability.TOOLS}


async def test_probe_route_does_not_regrant_existing_cap():
    overrides = _FakeOverrides()
    state = _GrantingState(overrides)
    prober = _make_prober(
        _FakeLifecycle(_Resp('{"result":"ok"}', finish="tool_calls")), state, overrides
    )
    # Already has JSON_SCHEMA + JSON_MODE; only TOOLS should be granted.
    route = _route(caps=Capability.CHAT | Capability.JSON_SCHEMA | Capability.JSON_MODE)

    await prober._probe_route(route)

    granted_caps = {cap for _, cap in overrides.granted}
    assert granted_caps == {Capability.TOOLS}


# ---------------------------------------------------------------------------
# _probe_route_throttled early-returns
# ---------------------------------------------------------------------------


async def test_throttled_skips_low_availability():
    overrides = _FakeOverrides()
    state = SimpleNamespace(
        budgets=SimpleNamespace(availability=lambda provider: 0.05),  # < 0.1 threshold
        keys=SimpleNamespace(usable_count=lambda provider: 3),
        registry=SimpleNamespace(apply_capability_override=lambda *a, **k: None),
    )
    prober = _make_prober(_FakeLifecycle(_Resp('{"result":"ok"}')), state, overrides)
    prober._probe_route = _should_not_be_called  # type: ignore[assignment]

    await prober._probe_route_throttled(_route())
    # reached the early return; _probe_route never invoked
    assert prober._probe_route is _should_not_be_called


async def test_throttled_skips_no_usable_keys():
    overrides = _FakeOverrides()
    state = SimpleNamespace(
        budgets=SimpleNamespace(availability=lambda provider: 1.0),
        keys=SimpleNamespace(usable_count=lambda provider: 0),
        registry=SimpleNamespace(apply_capability_override=lambda *a, **k: None),
    )
    prober = _make_prober(_FakeLifecycle(_Resp('{"result":"ok"}')), state, overrides)
    prober._probe_route = _should_not_be_called  # type: ignore[assignment]

    await prober._probe_route_throttled(_route())
    assert prober._probe_route is _should_not_be_called


async def test_throttled_runs_probe_when_healthy():
    overrides = _FakeOverrides()
    state = _GrantingState(overrides)
    lifecycle = _FakeLifecycle(_Resp('{"result":"ok"}'))
    prober = _make_prober(lifecycle, state, overrides)
    ran = []

    async def _fake_probe(route):
        ran.append(route)

    prober._probe_route = _fake_probe  # type: ignore[assignment]

    await prober._probe_route_throttled(_route())
    assert ran  # probe actually executed


def test_global_probe_limit_constant_is_small():
    # Guards against thundering-herd auth exhaustion.
    assert _GLOBAL_PROBE_LIMIT <= 5
