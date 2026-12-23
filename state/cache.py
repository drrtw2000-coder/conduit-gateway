"""
Two-tier quality-aware cache: in-memory LRU + LMDB persistence.

Cache key covers:
- tenant
- content hash (blake2b of canonical content)
- response_format tag and schema hash
- sampling signature (max_tokens, stop, seed)
- workload tag

Quality admission happens at read time: every cache entry records the IQ
of the route that served it (`served_iq`); `get(key, min_iq=...)` returns
the entry only when `entry.served_iq >= min_iq`. A request with min_iq=70
will not hit an entry served from a 50-IQ route, but the key itself is
floor-agnostic so a higher-IQ entry written by a 0-floor tenant remains
reachable for a 70-floor tenant. The orchestrator computes min_iq from
tenant policy + workload class.

Eligibility for cache is determined separately for request (is_cacheable)
and response (eligible). Both are conservative.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import struct
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import orjson

from kernel.clock import WallTime, now_wall
from kernel.identity import RouteKey, TenantId
from kernel.types import (
    CanonicalRequest,
    Content,
    ImagePart,
    NormalizedResponse,
    ResponseFormatJsonObject,
    ResponseFormatJsonSchema,
    ResponseFormatText,
    TextPart,
)
from state.protocols import CacheEntry, CacheKey

__all__ = ["QualityAwareCache"]


log = logging.getLogger(__name__)


try:
    import lmdb

    _HAS_LMDB = True
except ImportError:
    _HAS_LMDB = False
    lmdb = None  # type: ignore[assignment]


_HOT_LRU_SIZE: Final[int] = 1024
_MIN_CONTENT_BYTES: Final[int] = 16
_VERSION: Final[int] = 2  # bumped to invalidate cache on format change


@dataclass(frozen=True, slots=True)
class _CacheKey:
    tenant: TenantId
    content_hash: bytes
    response_format_tag: str
    schema_hash: bytes | None
    sampling_signature: bytes
    workload_tag: str

    def to_bytes(self) -> bytes:
        h = hashlib.blake2b(digest_size=32)
        h.update(struct.pack(">I", _VERSION))
        h.update(self.tenant.encode())
        h.update(b"\x00")
        h.update(self.content_hash)
        h.update(self.response_format_tag.encode())
        if self.schema_hash:
            h.update(self.schema_hash)
        h.update(self.sampling_signature)
        h.update(self.workload_tag.encode())
        h.update(b"\x00")
        return h.digest()


@dataclass(slots=True)
class _CacheEntry:
    response: NormalizedResponse
    served_route: RouteKey
    served_iq: int
    cached_at: float
    hit_count: int = 0


class QualityAwareCache:
    def __init__(
        self,
        cache_dir: Path,
        ttl_s: float = 3600.0,
        max_disk_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        self._cache_dir = cache_dir
        self._ttl = ttl_s
        self._max_disk = max_disk_bytes
        self._hot: OrderedDict[bytes, _CacheEntry] = OrderedDict()
        self._lock = asyncio.Lock()
        self._env: Any = None
        self._stats: dict[str, int] = {
            "hits_hot": 0,
            "hits_disk": 0,
            "misses": 0,
            "puts": 0,
            "evicted": 0,
        }

    async def open(self) -> None:
        if not _HAS_LMDB or self._max_disk <= 0:
            if not _HAS_LMDB:
                log.warning("lmdb not installed; cache is hot-tier only")
            return
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._env = lmdb.open(
            str(self._cache_dir),
            map_size=self._max_disk * 2,
            max_dbs=4,
            metasync=False,
            sync=False,
            map_async=True,
        )

    async def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None

    # ----- Protocol contract --------------------------------------------

    def is_cacheable(self, req: CanonicalRequest) -> bool:
        if req.bypass_cache:
            return False
        if req.stream:
            return False
        if req.tools:
            return False
        return req.sampling.temperature <= 0.05

    def eligible(self, req: CanonicalRequest, resp: NormalizedResponse) -> bool:
        if resp.content.is_empty:
            return False
        if resp.content.has_tool_uses():
            return False
        char_count = sum(len(p.text) for p in resp.content.parts if isinstance(p, TextPart))
        return char_count >= _MIN_CONTENT_BYTES

    def make_key(self, req: CanonicalRequest) -> CacheKey:
        h = hashlib.blake2b(digest_size=24)

        # Hash parts directly to avoid massive string allocation from text_only()
        for part in req.system.parts:
            if isinstance(part, TextPart):
                h.update(part.text.encode("utf-8"))
            elif isinstance(part, ImagePart):
                if isinstance(part.data, bytes):
                    h.update(part.data)
                else:
                    h.update(part.data.encode("utf-8"))
            else:
                # Type-tag unknown parts so they at least cannot collide
                # with their absence (e.g. a future AudioPart request
                # must not collide with an empty-audio request). Hash,
                # never raise -- serving must never crash on hashing.
                h.update(b"\x02part:")
                h.update(type(part).__name__.encode("utf-8"))
                data = getattr(part, "data", None)
                if isinstance(data, bytes):
                    h.update(data)
                elif isinstance(data, str):
                    h.update(data.encode("utf-8"))
        h.update(b"\x00")

        for m in req.messages:
            h.update(m.role.encode("utf-8"))
            h.update(b":")
            for part in m.content.parts:
                if isinstance(part, TextPart):
                    h.update(part.text.encode("utf-8"))
                elif isinstance(part, ImagePart):
                    if isinstance(part.data, bytes):
                        h.update(part.data)
                    else:
                        h.update(part.data.encode("utf-8"))
                else:
                    # Type-tag unknown parts so they at least cannot
                    # collide with their absence. Hash, never raise.
                    h.update(b"\x02part:")
                    h.update(type(part).__name__.encode("utf-8"))
                    data = getattr(part, "data", None)
                    if isinstance(data, bytes):
                        h.update(data)
                    elif isinstance(data, str):
                        h.update(data.encode("utf-8"))
            h.update(b"\x00")
        content_hash = h.digest()

        rf = req.response_format
        rf_tag = "text"
        schema_hash: bytes | None = None
        if isinstance(rf, ResponseFormatText):
            rf_tag = "text"
        elif isinstance(rf, ResponseFormatJsonObject):
            rf_tag = "json_object"
        elif isinstance(rf, ResponseFormatJsonSchema):
            rf_tag = "json_schema"
            schema_hash = rf.schema_hash

        s = req.sampling
        sig = hashlib.blake2b(digest_size=16)
        sig.update(struct.pack(">I", s.max_tokens))
        for stop in s.stop:
            sig.update(stop.encode("utf-8"))
        if s.seed is not None:
            sig.update(struct.pack(">i", s.seed))
        sampling_signature = sig.digest()

        return _CacheKey(
            tenant=req.tenant,
            content_hash=content_hash,
            response_format_tag=rf_tag,
            schema_hash=schema_hash,
            sampling_signature=sampling_signature,
            # Workload tag fallback: when the request omits a workload, we
            # default the tag to "chat" so the cache key is still usable. The
            # enum's .value is the StrEnum string, so a known workload tag
            # round-trips verbatim and only the absent case maps to "chat".
            workload_tag=(req.workload.value if req.workload else "chat"),
        )

    async def get(self, key: CacheKey, min_iq: int = 0) -> CacheEntry | None:
        k = key.to_bytes()
        hit = self._hot.get(k)
        if hit is not None:
            if not self._is_fresh(hit):
                # Only evict on staleness; a quality-floor miss must NOT
                # drop a perfectly good entry that a lower min_iq request
                # could still serve.
                del self._hot[k]
            elif hit.served_iq >= min_iq:
                self._hot.move_to_end(k)
                hit.hit_count += 1
                self._stats["hits_hot"] += 1
                return hit
        if self._env is not None:
            entry = await asyncio.to_thread(self._read_disk, k)
            if entry is not None and self._is_fresh(entry) and entry.served_iq >= min_iq:
                self._stats["hits_disk"] += 1
                self._promote_to_hot(k, entry)
                return entry
        self._stats["misses"] += 1
        return None

    async def put(self, key: CacheKey, resp: NormalizedResponse, served_iq: int = 0) -> None:
        if resp.cost_usd < 0:
            log.warning(
                "cache.put rejected negative cost %r from %s",
                resp.cost_usd,
                resp.served_route,
            )
            return  # sanity
        k = key.to_bytes()
        entry = _CacheEntry(
            response=resp,
            served_route=resp.served_route,
            served_iq=int(served_iq),
            cached_at=float(now_wall()),
        )

        # Hot cache mutation is synchronous and atomic in the asyncio event loop.
        # We DO NOT need an asyncio.Lock here, and removing it allows concurrent disk writes.
        self._promote_to_hot(k, entry)
        self._stats["puts"] += 1

        # Allow concurrent disk writes by offloading to thread pool without blocking the loop
        if self._env is not None:
            await asyncio.to_thread(self._write_disk, k, entry)

    def stats(self) -> dict[str, int]:
        return dict(self._stats)

    # ----- Internals -----------------------------------------------------

    def _is_fresh(self, entry: _CacheEntry) -> bool:
        return (float(now_wall()) - entry.cached_at) < self._ttl

    def _promote_to_hot(self, k: bytes, entry: _CacheEntry) -> None:
        if k in self._hot:
            self._hot.move_to_end(k)
            self._hot[k] = entry
            return
        self._hot[k] = entry
        while len(self._hot) > _HOT_LRU_SIZE:
            self._hot.popitem(last=False)
            self._stats["evicted"] += 1

    def _read_disk(self, k: bytes) -> _CacheEntry | None:
        with self._env.begin() as txn:
            raw = txn.get(k)
        if raw is None:
            return None
        try:
            return _deserialize_entry(raw)
        except Exception as exc:
            log.warning("cache disk deserialize failed: %s", exc)
            return None

    def _write_disk(self, k: bytes, entry: _CacheEntry) -> None:
        raw = _serialize_entry(entry)
        with self._env.begin(write=True) as txn:
            txn.put(k, raw)


def _serialize_entry(entry: _CacheEntry) -> bytes:
    text_parts = [p.text for p in entry.response.content.parts if isinstance(p, TextPart)]
    payload = {
        "v": 1,
        "text": "\n".join(text_parts),
        "finish_reason": entry.response.finish_reason,
        "prompt_tokens": entry.response.prompt_tokens,
        "completion_tokens": entry.response.completion_tokens,
        "served_route": str(entry.response.served_route),
        "served_iq": entry.served_iq,
        "cached_at": entry.cached_at,
        "cost_usd": entry.response.cost_usd,
    }
    # orjson is 5-10x faster than standard json and returns bytes natively
    return orjson.dumps(payload)


def _deserialize_entry(raw: bytes) -> _CacheEntry:
    d = orjson.loads(raw)
    resp = NormalizedResponse(
        content=Content(parts=(TextPart(text=d["text"]),)),
        finish_reason=d["finish_reason"],
        prompt_tokens=d["prompt_tokens"],
        completion_tokens=d["completion_tokens"],
        served_route=RouteKey(d["served_route"]),
        served_at=WallTime(d["cached_at"]),
        latency_s=0.0,
        cost_usd=d.get("cost_usd", 0.0),
    )
    return _CacheEntry(
        response=resp,
        served_route=RouteKey(d["served_route"]),
        served_iq=d["served_iq"],
        cached_at=d["cached_at"],
    )
