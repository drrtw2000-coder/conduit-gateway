"""Test time-based posterior decay on RouteState."""

from kernel.types import (
    POSTERIOR_HALF_LIFE_S,
    BetaPosterior,
    CircuitState,
    CircuitStatus,
    RouteState,
)


def _rs(alpha, beta, last):
    return RouteState(
        circuit=CircuitStatus(CircuitState.CLOSED, None, None, 0, None),
        success_posterior=BetaPosterior(alpha=alpha, beta=beta),
        latency_ewma_s=0.0,
        latency_p95_s=0.0,
        last_event_at=last,
        iq_observed=None,
        iq_variance=None,
        workload_iq={},
        consecutive_failures=0,
    )


def test_recent_no_decay():
    rs = _rs(10.0, 40.0, 1000.0)
    assert rs.effective_posterior(1005.0).mean == rs.success_posterior.mean  # dt<=60


def test_idle_widens_posterior():
    rs = _rs(10.0, 40.0, 1000.0)
    eff = rs.effective_posterior(1000.0 + 2 * POSTERIOR_HALF_LIFE_S)  # 2 half-lives
    assert eff.alpha < 10.0 and eff.beta < 40.0  # evidence shrinks (less certain)
    assert eff.alpha >= 1.0 and eff.beta >= 1.0  # floored


def test_lopsided_idle_drifts_toward_neutral():
    # Heavy decay + floor => a very-bad idle route's mean drifts up toward neutral.
    rs = _rs(2.0, 40.0, 1000.0)  # mean ~0.048
    eff = rs.effective_posterior(1000.0 + 4 * POSTERIOR_HALF_LIFE_S)
    assert eff.mean > rs.success_posterior.mean  # recovery pressure (deterministic)


def test_none_last_event_is_identity():
    rs = _rs(3.0, 3.0, None)
    assert rs.effective_posterior(9_999.0) is rs.success_posterior
