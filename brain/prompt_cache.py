"""
Prompt cache awareness tracker.
Tracks which routes have been recently used for which content prefixes,
per tenant. The Brain uses this to prefer routes with warm prompt caches.
"""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Final

from kernel.identity import RouteKey, TenantId

__all__ = ["PromptCacheTracker"]


_MAX_ENTRIES: Final[int] = 4096
_TTL_S: Final[float] = 300.0  # 5 minutes
_PREFIX_BYTES: Final[int] = 512  # hash first N chars of content


@dataclass(slots=True)
class _CacheHit:
    route: RouteKey
    last_used: float
    hit_count: int = 1


class PromptCacheTracker:
    """
    LRU tracker of (tenant, prefix_hash) -> route_key.
    Thread-safe for single-writer (the lifecycle) / multi-reader (the Brain).
    """

    def __init__(
        self,
        *,
        max_entries: int = _MAX_ENTRIES,
        ttl_s: float = _TTL_S,
    ) -> None:
        self._max = max_entries
        self._ttl = ttl_s
        self._store: OrderedDict[tuple[TenantId, bytes], _CacheHit] = OrderedDict()

    @staticmethod
    def prefix_hash(system_text: str, first_message_text: str) -> bytes:
        """Hash the content prefix that providers cache."""
        h = hashlib.blake2b(digest_size=16)
        h.update(system_text[:_PREFIX_BYTES].encode("utf-8", errors="replace"))
        h.update(b"\x00")
        h.update(first_message_text[:_PREFIX_BYTES].encode("utf-8", errors="replace"))
        return h.digest()

    def record(
        self,
        tenant: TenantId,
        prefix: bytes,
        route: RouteKey,
    ) -> None:
        """Record that a route was used for a given content prefix."""
        key = (tenant, prefix)
        existing = self._store.get(key)
        if existing is not None:
            existing.route = route
            existing.last_used = time.time()
            existing.hit_count += 1
            self._store.move_to_end(key)
        else:
            self._store[key] = _CacheHit(route=route, last_used=time.time())
            while len(self._store) > self._max:
                self._store.popitem(last=False)

    def hits_for(
        self,
        tenant: TenantId,
        prefix: bytes,
    ) -> frozenset[str]:
        """Return route keys with warm caches for this tenant+prefix."""
        key = (tenant, prefix)
        hit = self._store.get(key)
        if hit is None:
            return frozenset()
        if time.time() - hit.last_used > self._ttl:
            del self._store[key]
            return frozenset()
        self._store.move_to_end(key)
        return frozenset({str(hit.route)})

    def stats(self) -> dict[str, int]:
        return {"entries": len(self._store)}
