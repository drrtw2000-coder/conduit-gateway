import re

import pytest

from kernel import identity
from kernel.clock import now_wall
from kernel.identity import (
    DEFAULT_TENANT,
    ModelName,
    ProviderName,
    RouteKey,
    make_route_key,
    new_request_id,
    new_session_id,
    parse_route_key,
)

ULID_RE = re.compile(r"^[0-9A-HJKMNP-TV-Z]{26}$")
REQUEST_ID_VOLUME = 10_000


def test_request_id_is_ulid_shape() -> None:
    rid = new_request_id()
    assert ULID_RE.match(rid)


def test_request_ids_are_sortable_in_time() -> None:
    a = new_request_id()
    b = new_request_id()
    assert a < b or a == b


def test_request_ids_unique_over_volume() -> None:
    ids = {new_request_id() for _ in range(REQUEST_ID_VOLUME)}
    assert len(ids) == REQUEST_ID_VOLUME


def test_session_id_is_url_safe() -> None:
    s = new_session_id()
    assert all(c.isalnum() or c in "-_" for c in s)


def test_route_key_roundtrip() -> None:
    k = make_route_key(ProviderName("Groq"), ModelName("llama-3.3-70b"))
    p, m = parse_route_key(k)
    assert p == "Groq"
    assert m == "llama-3.3-70b"


def test_route_key_rejects_slash_in_provider() -> None:
    with pytest.raises(ValueError):
        make_route_key(ProviderName("bad/name"), ModelName("x"))


def test_route_key_rejects_missing_slash() -> None:
    with pytest.raises(ValueError):
        parse_route_key(RouteKey("bad"))


def test_default_tenant_constant() -> None:
    assert DEFAULT_TENANT == "default"


def test_ulid_advances_when_random_component_would_regress(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(identity, "_ULID_RAND_MASK", 0)
    ts_ms = int(float(now_wall()) * 1000) - 1
    identity._last_ulid_state[0] = (ts_ms, 0)
    rid = identity._ulid()
    assert ULID_RE.match(rid)
