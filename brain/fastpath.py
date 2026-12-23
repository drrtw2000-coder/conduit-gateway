"""
Memoized routing decisions.

For a given (tenant, workload, capability_signature, context_bucket,
requested_model_normalized, requested_provider, state_version), the
selection is stable until state_version changes.

The fast path lives in front of the full scorer. Hit -> return cached
selection in O(1) microseconds. Miss -> fall through to full pipeline,
populate cache.

Eviction: LRU with a hard cap. State version bumps invalidate naturally
(stale entries fail their version check on read).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import NamedTuple

from brain.selector import Selection
from kernel.identity import ModelName, ProviderName, RouteKey, TenantId
from kernel.types import WorkloadClass

__all__ = ["FastPathCache", "FastPathKey"]


class FastPathKey(NamedTuple):
    tenant: TenantId
    workload: WorkloadClass
    capability_signature: int
    context_bucket: str
    requested_model: ModelName | None
    requested_provider: ProviderName | None
    availability_band: int


@dataclass(slots=True)
class _CachedSelection:
    candidates: tuple[RouteKey, ...]
    state_version: int


class FastPathCache:
    def __init__(self, capacity: int) -> None:
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        self._capacity = capacity
        self._store: OrderedDict[FastPathKey, _CachedSelection] = OrderedDict()
        self._hits = 0
        self._misses = 0

    def get(self, key: FastPathKey, current_version: int) -> tuple[RouteKey, ...] | None:
        cached = self._store.get(key)
        if cached is None:
            self._misses += 1
            return None
        if cached.state_version != current_version:
            del self._store[key]
            self._misses += 1
            return None
        self._store.move_to_end(key)
        self._hits += 1
        return cached.candidates

    def put(self, key: FastPathKey, selection: Selection) -> None:
        keys = tuple(c.snapshot.route.key for c in selection.candidates)
        cached = _CachedSelection(candidates=keys, state_version=selection.state_version)
        if key in self._store:
            self._store.move_to_end(key)
            self._store[key] = cached
            return
        self._store[key] = cached
        while len(self._store) > self._capacity:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()

    def stats(self) -> dict[str, int | float]:
        total = self._hits + self._misses
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self._hits / total if total else 0,
            "size": len(self._store),
        }


def context_bucket_for(estimated_tokens: int) -> str:
    """Bucketize estimated input tokens into a small set of buckets."""
    if estimated_tokens < 2_000:
        return "tiny"
    if estimated_tokens < 8_000:
        return "small"
    if estimated_tokens < 32_000:
        return "mid"
    if estimated_tokens < 128_000:
        return "large"
    return "huge"
