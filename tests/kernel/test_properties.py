from hypothesis import given
from hypothesis import strategies as st

from kernel.errors import ErrorClass
from kernel.types import BetaPosterior, Capability


@given(st.sampled_from(list(ErrorClass)))
def test_every_error_class_has_finite_cooldown(ec: ErrorClass) -> None:
    c = ec.default_cooldown_s
    assert c >= 0
    assert c < 10_000


@given(st.lists(st.sampled_from(["CHAT", "STREAMING", "TOOLS", "JSON_MODE"])))
def test_capability_parse_is_idempotent(names: list[str]) -> None:
    a = Capability.parse(names)
    b = Capability.parse(a.names())
    assert a == b


@given(
    st.floats(min_value=0.1, max_value=100.0),
    st.floats(min_value=0.1, max_value=100.0),
)
def test_beta_mean_in_range(alpha: float, beta: float) -> None:
    p = BetaPosterior(alpha=alpha, beta=beta)
    assert 0.0 < p.mean < 1.0


@given(st.floats(min_value=0.1, max_value=10.0))
def test_beta_decay_preserves_mean(alpha: float) -> None:
    p = BetaPosterior(alpha=alpha, beta=alpha)
    d = p.decayed(0.5)
    assert abs(p.mean - d.mean) < 1e-9


@given(st.booleans(), st.floats(min_value=0.1, max_value=10.0))
def test_beta_update_moves_mean(success: bool, weight: float) -> None:
    p = BetaPosterior.prior()
    u = p.updated(success, weight=weight)
    if success:
        assert u.mean > p.mean
    else:
        assert u.mean < p.mean
