"""Wave 3 — C5: replay version skew fix.

``_record_replay`` must take a decision-time ``state_version`` rather than
re-snapshotting the bus (which may have advanced since the decision)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from kernel.identity import ProviderName, RequestId, RouteKey, TenantId
from kernel.types import WorkloadClass
from orchestration.lifecycle import Lifecycle


def _fake_candidate(key_str: str = "Groq/llama-3.1-8b"):
    route = SimpleNamespace(
        key=RouteKey(key_str),
        provider=ProviderName("Groq"),
        iq_curated=70,
    )
    snap = SimpleNamespace(route=route, state=None)
    return SimpleNamespace(
        snapshot=snap,
        score=0.42,
        features={"lat": 0.1, "iq": 70.0},
    )


def _fake_decision(candidates):
    return SimpleNamespace(
        selection=SimpleNamespace(candidates=tuple(candidates)),
        workload=WorkloadClass.CHAT,
        fast_path_hit=True,
        explored=False,
    )


def _fake_request():
    return SimpleNamespace(
        id=RequestId("r-1"),
        tenant=TenantId("default"),
    )


def test_record_replay_uses_passed_in_state_version() -> None:
    """C5 fix: _record_replay must read state_version from its parameter,
    not from a fresh bus.snapshot() call (which can drift)."""
    # Build a Lifecycle instance with just enough attributes wired.
    lc = Lifecycle.__new__(Lifecycle)
    sink = MagicMock()
    lc._replay_sink = sink

    # If _record_replay re-snapshots, this returns the wrong version and
    # also increments call_count. With the C5 fix, neither happens.
    snap = MagicMock()
    snap.state_version = 999_999
    lc._state = SimpleNamespace(bus=SimpleNamespace(snapshot=MagicMock(return_value=snap)))

    decision = _fake_decision([_fake_candidate()])
    lc._record_replay(_fake_request(), decision, state_version=42)

    sink.push.assert_called_once()
    rec = sink.push.call_args[0][0]
    assert rec.state_version == 42
    # Defensive: confirm we did NOT call bus.snapshot() (the C5 fix).
    assert lc._state.bus.snapshot.call_count == 0
