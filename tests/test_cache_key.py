"""Test that workload tiers produce distinct cache keys."""

from dataclasses import dataclass
from pathlib import Path

from kernel.types import (
    CanonicalRequest,
    Content,
    Message,
    ResponseFormatText,
    SamplingParams,
    TextPart,
    WorkloadClass,
)
from state.cache import QualityAwareCache


def _make_cache() -> QualityAwareCache:
    return QualityAwareCache(cache_dir=Path("/tmp/x"), ttl_s=1.0)


def _make_req(workload) -> CanonicalRequest:
    from kernel.clock import duration, now_mono
    from kernel.identity import RequestId, SessionId, TenantId

    now = now_mono()
    return CanonicalRequest(
        id=RequestId("test-cache-key"),
        tenant=TenantId("test"),
        session=SessionId("s"),
        received_at=now,
        deadline=now + duration(30.0),
        system=Content.empty(),
        messages=(Message(role="user", content=Content.text("hello")),),
        tools=(),
        tool_choice=None,  # type: ignore[arg-type]
        response_format=ResponseFormatText(),
        sampling=SamplingParams(max_tokens=64, temperature=0.0),
        stream=False,
        requested_model=None,
        requested_provider=None,
        workload=workload,
    )


def test_workload_tiers_do_not_collide():
    c = _make_cache()
    k_max = c.make_key(_make_req(WorkloadClass.MAX)).to_bytes()
    k_turbo = c.make_key(_make_req(WorkloadClass.TURBO)).to_bytes()
    k_chat = c.make_key(_make_req(WorkloadClass.CHAT)).to_bytes()
    assert k_max != k_turbo
    assert k_max != k_chat
    assert k_turbo != k_chat


# ---------------------------------------------------------------------------
# M1: unknown part types are type-tagged (W4)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class _EmptyAudioPart:
    """Stands in for a future AudioPart that has no ``data`` attribute."""

    pass


@dataclass(frozen=True, slots=True)
class _MysteryPart:
    """Unknown part type with a ``data`` bytes field."""

    data: bytes


def _make_req_with_parts(parts) -> CanonicalRequest:
    from kernel.clock import duration, now_mono
    from kernel.identity import RequestId, SessionId, TenantId

    now = now_mono()
    return CanonicalRequest(
        id=RequestId("test-cache-key-m1"),
        tenant=TenantId("test"),
        session=SessionId("s"),
        received_at=now,
        deadline=now + duration(30.0),
        system=Content.empty(),
        messages=(Message(role="user", content=Content(parts=tuple(parts))),),
        tools=(),
        tool_choice=None,  # type: ignore[arg-type]
        response_format=ResponseFormatText(),
        sampling=SamplingParams(max_tokens=64, temperature=0.0),
        stream=False,
        requested_model=None,
        requested_provider=None,
        workload=WorkloadClass.CHAT,
    )


def test_unknown_part_type_does_not_collide_with_empty():
    """
    Regression for M1: an unknown part type (e.g. a future AudioPart
    that the cache does not know about) must not collide with a plain
    text-only request. Without the type-tag, both requests would hash
    to the same key, returning a stale empty-audio response for a
    real request.
    """
    c = _make_cache()
    # Plain text-only request (the "empty-audio" stand-in).
    k_text = c.make_key(_make_req_with_parts((TextPart(text="hello"),))).to_bytes()
    # Unknown part type with no ``data`` attribute -- the must-not-crash
    # path through getattr(..., None).
    k_unknown = c.make_key(_make_req_with_parts((_EmptyAudioPart(),))).to_bytes()
    assert k_text != k_unknown


def test_unknown_part_type_hashes_distinct_data():
    """
    The type-tag must also fold the ``data`` bytes/str into the hash so
    two different unknown parts of the same class still produce
    different keys.
    """
    c = _make_cache()
    k_a = c.make_key(_make_req_with_parts((_MysteryPart(data=b"alpha"),))).to_bytes()
    k_b = c.make_key(_make_req_with_parts((_MysteryPart(data=b"beta"),))).to_bytes()
    assert k_a != k_b


def test_unknown_part_does_not_crash_serving():
    """
    Hashing must NEVER raise -- serving must not crash on an unknown
    part. The cache key is the surface, not a guard.
    """
    c = _make_cache()
    # Should not raise (it would have raised an AttributeError on
    # ``part.data`` before the W4 else-branch was added).
    key = c.make_key(_make_req_with_parts((_EmptyAudioPart(),)))
    assert key is not None
    assert isinstance(key.to_bytes(), bytes)
