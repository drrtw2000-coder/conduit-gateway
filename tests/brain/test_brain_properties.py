from hypothesis import given, settings
from hypothesis import strategies as st

from brain.router import Brain
from ops.settings import RoutingSettings, WorkloadSettings
from tests.brain.test_calibration import _req, _route, _Snap


@settings(max_examples=200)
@given(
    st.lists(
        st.tuples(
            st.text(min_size=1, max_size=10, alphabet="ABCDE"),
            st.text(min_size=1, max_size=10, alphabet="mnopq"),
            st.integers(min_value=0, max_value=100),
            st.floats(min_value=0.01, max_value=10.0),
        ),
        min_size=1,
        max_size=20,
        unique_by=lambda t: f"{t[0]}/{t[1]}",
    )
)
def test_brain_never_returns_empty_selection_for_viable_routes(routes):
    brain = Brain.from_settings(
        RoutingSettings(pool_size=4, exploration_rate=0.0), WorkloadSettings(), seed=0
    )
    snap = _Snap([_route(p, m, iq=iq, latency=lat) for p, m, iq, lat in routes])
    avail = {p: 1.0 for p, _, _, _ in routes}
    d = brain.select(_req(), snap, provider_availability=avail)
    assert len(d.selection.candidates) >= 1


@settings(max_examples=100)
@given(seed=st.integers(min_value=0, max_value=10000))
def test_determinism_given_no_exploration(seed):
    brain1 = Brain.from_settings(
        RoutingSettings(pool_size=4, exploration_rate=0.0), WorkloadSettings(), seed=seed
    )
    brain2 = Brain.from_settings(
        RoutingSettings(pool_size=4, exploration_rate=0.0), WorkloadSettings(), seed=seed
    )
    snap = _Snap([_route("A", "m1", iq=70), _route("B", "m2", iq=60)])
    d1 = brain1.select(_req(), snap, provider_availability={"A": 1, "B": 1})
    d2 = brain2.select(_req(), snap, provider_availability={"A": 1, "B": 1})
    keys1 = [c.snapshot.route.key for c in d1.selection.candidates]
    keys2 = [c.snapshot.route.key for c in d2.selection.candidates]
    assert keys1 == keys2
