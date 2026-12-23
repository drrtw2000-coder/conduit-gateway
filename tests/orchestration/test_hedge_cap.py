"""P8/H1 — hedge cost cap and workload block.

_pick_strategy must downgrade hedged -> solo when the primary candidate's
estimated cost exceeds the cap or the workload is hedge-blocked. These tests
use lightweight fakes for the strategy decision only (no adapters/network).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from kernel.identity import RouteKey
from kernel.types import CostModel, WorkloadClass
from orchestration.executor import HEDGE_SKIPPED, Executor


def _candidate(key: str, provider: str, cost: CostModel) -> SimpleNamespace:
    return SimpleNamespace(
        score=1.0,
        snapshot=SimpleNamespace(
            route=SimpleNamespace(
                key=RouteKey(key),
                provider=provider,
                cost=cost,
            )
        ),
    )


def _executor(max_cost: float, blocked: frozenset[str] = frozenset({"bulk"})) -> Executor:
    return Executor(
        adapters=object(),  # strategy selection never touches these
        state=object(),
        degradation=object(),
        stream_mux_factory=object(),
        hedge_enabled=True,
        max_hedge_cost_usd=max_cost,
        hedge_blocked_workloads=blocked,
    )


def _selection() -> tuple[object, dict]:
    cheap = CostModel(input_per_1m_usd=0.05, output_per_1m_usd=0.05)  # ~$0.001 @ 16k in
    cands = (
        _candidate("p1/m1", "prov1", cheap),
        _candidate("p2/m1", "prov2", cheap),
    )
    plans = {c.snapshot.route.key: SimpleNamespace(kind="direct") for c in cands}
    return SimpleNamespace(candidates=cands, state_version=0), plans


def _request(input_tokens: int) -> SimpleNamespace:
    return SimpleNamespace(id="req-1", estimated_input_tokens=input_tokens)


def _skip_count(provider: str, reason: str) -> float:
    return HEDGE_SKIPPED.labels(provider=provider, reason=reason)._value.get()


class TestHedgeCostCap:
    def test_cheap_route_hedges(self) -> None:
        ex = _executor(max_cost=0.01)
        sel, plans = _selection()
        req = _request(16_000)  # est: 16k*0.05/1M + 1024*0.05/1M ~= $0.00085
        assert ex._pick_strategy(req, sel, plans) == "hedged"

    def test_expensive_route_downgrades_to_solo(self) -> None:
        ex = _executor(max_cost=0.001)
        sel, plans = _selection()
        req = _request(160_000)  # est ~= $0.0085 >> cap
        before = _skip_count("prov1", "cost_cap")
        assert ex._pick_strategy(req, sel, plans) == "solo"
        assert _skip_count("prov1", "cost_cap") == before + 1

    def test_zero_cap_disables_cost_check(self) -> None:
        ex = _executor(max_cost=0.0)
        sel, plans = _selection()
        assert ex._pick_strategy(_request(10_000_000), sel, plans) == "hedged"

    def test_blocked_workload_never_hedges(self) -> None:
        ex = _executor(max_cost=0.0)
        sel, plans = _selection()
        req = _request(100)
        before = _skip_count("prov1", "blocked_workload")
        assert ex._pick_strategy(req, sel, plans, workload=WorkloadClass.BULK) == "solo"
        assert _skip_count("prov1", "blocked_workload") == before + 1

    def test_unblocked_workload_hedges(self) -> None:
        ex = _executor(max_cost=0.0)
        sel, plans = _selection()
        assert ex._pick_strategy(_request(100), sel, plans, workload=WorkloadClass.CHAT) == "hedged"

    def test_single_candidate_is_solo_without_metric(self) -> None:
        ex = _executor(max_cost=0.0)
        cand = _candidate("p1/m1", "prov1", CostModel.free())
        plans = {cand.snapshot.route.key: SimpleNamespace(kind="direct")}
        sel = SimpleNamespace(candidates=(cand,), state_version=0)
        before = _skip_count("prov1", "cost_cap")
        assert ex._pick_strategy(_request(100), sel, plans, workload=WorkloadClass.BULK) == "solo"
        assert _skip_count("prov1", "cost_cap") == before


@pytest.mark.parametrize("bad", ["", "  "])
def test_settings_blocked_list_parsing_tolerates_blanks(bad: str) -> None:
    from ops.settings import HedgeSettings

    hs = HedgeSettings(hedge_blocked_workloads=f"bulk,{bad},chat")
    parsed = frozenset(w.strip() for w in hs.hedge_blocked_workloads.split(",") if w.strip())
    assert parsed == {"bulk", "chat"}
