from __future__ import annotations

import os
import secrets
import threading
from typing import Final, NewType

from kernel.clock import now_wall

__all__ = [
    "DEFAULT_TENANT",
    "ModelName",
    "ProviderName",
    "RequestId",
    "RouteKey",
    "SessionId",
    "TenantId",
    "make_route_key",
    "new_request_id",
    "new_session_id",
    "parse_route_key",
]

RequestId = NewType("RequestId", str)
SessionId = NewType("SessionId", str)
TenantId = NewType("TenantId", str)
RouteKey = NewType("RouteKey", str)
ProviderName = NewType("ProviderName", str)
ModelName = NewType("ModelName", str)

DEFAULT_TENANT: Final[TenantId] = TenantId("default")

_ULID_ALPHABET: Final[str] = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_ULID_RAND_MASK: Final[int] = (1 << 80) - 1
_ULID_LOCK: Final[threading.Lock] = threading.Lock()
_last_ulid_state: list[tuple[int, int]] = [(0, 0)]


def _ulid() -> str:
    with _ULID_LOCK:
        last_ts_ms, last_rand = _last_ulid_state[0]
        ts_ms = int(float(now_wall()) * 1000)
        rand = int.from_bytes(os.urandom(10), "big")

        if ts_ms <= last_ts_ms:
            ts_ms = last_ts_ms + 1
            rand = 0
        elif rand <= last_rand:
            rand = (last_rand + 1) & _ULID_RAND_MASK
            if rand == 0:
                ts_ms += 1

        _last_ulid_state[0] = (ts_ms, rand)

    out = bytearray(26)
    for i in range(9, -1, -1):
        out[i] = ord(_ULID_ALPHABET[ts_ms & 0x1F])
        ts_ms >>= 5
    for i in range(25, 9, -1):
        out[i] = ord(_ULID_ALPHABET[rand & 0x1F])
        rand >>= 5
    return out.decode("ascii")


def new_request_id() -> RequestId:
    return RequestId(_ulid())


def new_session_id() -> SessionId:
    return SessionId(secrets.token_urlsafe(12))


def make_route_key(provider: ProviderName, model: ModelName) -> RouteKey:
    p = str(provider)
    if "/" in p:
        raise ValueError(f"provider name may not contain '/': {p!r}")
    return RouteKey(f"{p}/{model}")


def parse_route_key(key: RouteKey) -> tuple[ProviderName, ModelName]:
    s = str(key)
    if "/" not in s:
        raise ValueError(f"invalid route key: {s!r}")
    p, m = s.split("/", 1)
    return ProviderName(p), ModelName(m)
