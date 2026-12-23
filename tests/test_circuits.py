"""Proves the half-open probe-claim invariants: single-claim, TTL expiry, token-guarded
release, and clearing on record_success. This is the anti-wedge guarantee."""

from __future__ import annotations

import state.circuits as circuits_mod
from kernel.clock import duration
from kernel.identity import RouteKey
from kernel.types import CircuitState
from state.circuits import _CLAIM_TTL_S, InMemoryCircuitRegistry

KEY = RouteKey("Groq/llama-3.1-8b-instant")


def _clock(monkeypatch):
    holder = {"t": 1000.0}
    monkeypatch.setattr(circuits_mod, "now_mono", lambda: holder["t"])
    return holder


def _make_half_open(reg: InMemoryCircuitRegistry, clock, t: float) -> None:
    # force_open at t0 with tiny cooldown; advance clock past open_until => HALF_OPEN.
    clock["t"] = t
    reg.force_open(KEY, duration(1.0), "test")  # open_until = t + 1
    clock["t"] = t + 5.0
    assert reg.status(KEY).state == CircuitState.HALF_OPEN


def test_single_probe_claim(monkeypatch):
    clock = _clock(monkeypatch)
    reg = InMemoryCircuitRegistry()
    _make_half_open(reg, clock, 1000.0)
    assert reg.probe_attempt(KEY, 1005.0) is True  # first claim wins
    assert reg.probe_attempt(KEY, 1006.0) is False  # second within TTL denied


def test_stale_claim_expires(monkeypatch):
    clock = _clock(monkeypatch)
    reg = InMemoryCircuitRegistry()
    _make_half_open(reg, clock, 1000.0)
    assert reg.probe_attempt(KEY, 1005.0) is True
    # Claimer never reported. After TTL, a fresh probe must be allowed (anti-wedge).
    assert reg.probe_attempt(KEY, 1005.0 + _CLAIM_TTL_S) is True


def test_release_probe_is_token_guarded(monkeypatch):
    clock = _clock(monkeypatch)
    reg = InMemoryCircuitRegistry()
    _make_half_open(reg, clock, 1000.0)
    assert reg.probe_attempt(KEY, 1005.0) is True
    reg.release_probe(KEY, 9999.0)  # wrong token -> no-op
    assert reg.probe_attempt(KEY, 1006.0) is False
    reg.release_probe(KEY, 1005.0)  # correct token -> clears
    assert reg.probe_attempt(KEY, 1007.0) is True


def test_record_success_clears_claim(monkeypatch):
    clock = _clock(monkeypatch)
    reg = InMemoryCircuitRegistry()
    _make_half_open(reg, clock, 1000.0)
    assert reg.probe_attempt(KEY, 1005.0) is True
    reg.record_success(KEY, 1006.0)
    assert KEY not in reg._half_open_claimed
    assert reg.status(KEY).state == CircuitState.CLOSED


def test_record_failure_clears_claim(monkeypatch):
    clock = _clock(monkeypatch)
    reg = InMemoryCircuitRegistry()
    _make_half_open(reg, clock, 1000.0)
    assert reg.probe_attempt(KEY, 1005.0) is True
    from kernel.errors import ErrorClass

    reg.record_failure(KEY, ErrorClass.TIMEOUT, 1006.0, None)
    assert KEY not in reg._half_open_claimed  # popped before opens_circuit branch
