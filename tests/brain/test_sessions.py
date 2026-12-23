from brain.sessions import SessionTracker
from kernel.identity import RouteKey, new_session_id
from kernel.types import WorkloadClass


def test_pin_for_non_agent_returns_none():
    st = SessionTracker()
    session = new_session_id()
    for wl in (WorkloadClass.CHAT, WorkloadClass.CODE, WorkloadClass.ESSAY, WorkloadClass.BULK):
        assert st.pin_for(session, wl) is None


def test_agent_pin_established_on_success():
    st = SessionTracker()
    session = new_session_id()
    route = RouteKey("X/gpt4")
    st.record_success(session, route, WorkloadClass.AGENT)
    assert st.pin_for(session, WorkloadClass.AGENT) == route


def test_unpin_after_failures():
    st = SessionTracker(unpin_after=2)
    session = new_session_id()
    route = RouteKey("X/gpt4")
    st.record_success(session, route, WorkloadClass.AGENT)
    st.record_failure(session, route, WorkloadClass.AGENT)
    assert st.pin_for(session, WorkloadClass.AGENT) == route
    st.record_failure(session, route, WorkloadClass.AGENT)
    assert st.pin_for(session, WorkloadClass.AGENT) is None


def test_capability_mismatch_unpins_immediately():
    st = SessionTracker()
    session = new_session_id()
    route = RouteKey("X/gpt4")
    st.record_success(session, route, WorkloadClass.AGENT)
    st.record_failure(session, route, WorkloadClass.AGENT, capability_mismatch=True)
    assert st.pin_for(session, WorkloadClass.AGENT) is None


def test_recent_successes_decay():
    st = SessionTracker()
    session = new_session_id()
    route = RouteKey("X/gpt4")
    st.record_success(session, route, WorkloadClass.CHAT)
    successes = st.recent_successes(session)
    assert str(route) in successes
    assert successes[str(route)] == 1


def test_clear_pin():
    st = SessionTracker()
    session = new_session_id()
    route = RouteKey("X/gpt4")
    st.record_success(session, route, WorkloadClass.AGENT)
    st.clear_pin(session)
    assert st.pin_for(session, WorkloadClass.AGENT) is None


def test_lru_eviction():
    st = SessionTracker(max_sessions=2)
    s1, s2, s3 = new_session_id(), new_session_id(), new_session_id()
    st.record_success(s1, RouteKey("A/x"), WorkloadClass.CHAT)
    st.record_success(s2, RouteKey("B/y"), WorkloadClass.CHAT)
    st.record_success(s3, RouteKey("C/z"), WorkloadClass.CHAT)
    stats = st.stats()
    assert stats["active"] == 2
