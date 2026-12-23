"""
KeyVault: per-key lifecycle.

A KeyVault knows:
- Which keys exist per provider (from collected env vars)
- Each key's state (ACTIVE/COOLING/EXHAUSTED/DEAD)
- When a key should auto-revive

It does NOT know about rate limits, circuits, or budgets. Those are
separate concerns composed by BudgetService.

Round-robin selection skips keys not in ACTIVE state. Auto-revival of
COOLING/EXHAUSTED happens on read (lazy state transition).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from kernel.clock import Duration, now_mono
from kernel.errors import ClassifiedError, ErrorClass
from kernel.identity import ProviderName
from state.protocols import KeyLease

__all__ = ["InMemoryKeyVault", "KeyState", "ProviderKeyConfig"]


log = logging.getLogger(__name__)


class KeyState(StrEnum):
    ACTIVE = "active"
    COOLING = "cooling"
    EXHAUSTED = "exhausted"
    DEAD = "dead"


_DEAD_REVIVE_AFTER_S: Final[float] = 600.0
_COOLING_DEFAULT_S: Final[float] = 30.0
_EXHAUSTED_DEFAULT_S: Final[float] = 60.0
_MAX_CONSEC_FAILURES_TO_KILL: Final[int] = 2


@dataclass(slots=True)
class _Key:
    api_key: str
    index: int
    state: KeyState = KeyState.ACTIVE
    state_until: float = 0.0
    consecutive_failures: int = 0
    last_used: float = 0.0


@dataclass(frozen=True, slots=True)
class ProviderKeyConfig:
    provider: ProviderName
    api_keys: tuple[str, ...]  # empty for public providers
    public: bool = False


@dataclass(frozen=True, slots=True)
class _Lease:
    provider: ProviderName
    api_key: str | None
    key_index: int


class InMemoryKeyVault:
    """In-memory KeyVault implementation."""

    def __init__(self, configs: dict[ProviderName, ProviderKeyConfig]) -> None:
        self._providers: dict[ProviderName, list[_Key]] = {}
        self._public: dict[ProviderName, bool] = {}
        self._cursor: dict[ProviderName, int] = {}
        for prov, cfg in configs.items():
            keys = [_Key(api_key=k, index=i) for i, k in enumerate(cfg.api_keys)]
            self._providers[prov] = keys
            self._public[prov] = cfg.public
            self._cursor[prov] = 0
        log.info(
            "KeyVault: %d providers (%d total keys, %d public)",
            len(configs),
            sum(len(c.api_keys) for c in configs.values()),
            sum(1 for c in configs.values() if c.public),
        )

    # ----- Protocol contract --------------------------------------------

    def usable_indices(self, provider: ProviderName) -> list[int]:
        if self._public.get(provider, False):
            return []
        keys = self._providers.get(provider, [])
        now_s = float(now_mono())
        start = self._cursor.get(provider, 0)
        n = len(keys)
        # Cursor-rotated order => max() tie-break resolves round-robin.
        return [
            idx
            for offset in range(n)
            if self._is_usable_now(keys[(idx := (start + offset) % n)], now_s)
        ]

    def lease_index(self, provider: ProviderName, index: int) -> KeyLease:
        keys = self._providers.get(provider)
        if not keys or index >= len(keys):
            return self.pick(provider)  # defensive fallback
        k = keys[index]
        k.last_used = float(now_mono())
        self._cursor[provider] = (index + 1) % len(keys)
        return _Lease(provider=provider, api_key=k.api_key, key_index=index)

    def is_key_usable(self, provider: ProviderName, key_index: int) -> bool:
        """Check if a specific key is currently usable. Read-only, no mutation.

        Used by BudgetService to revalidate a key after rate/sem acquisition,
        since the key may have transitioned to DEAD/COOLING during the wait.
        """
        if self._public.get(provider, False):
            return True
        keys = self._providers.get(provider)
        if not keys or key_index >= len(keys):
            return False
        k = keys[key_index]
        now_s = float(now_mono())
        return self._is_usable_now(k, now_s)

    def pick(self, provider: ProviderName) -> KeyLease:
        if self._public.get(provider, False):
            return _Lease(provider=provider, api_key=None, key_index=0)

        keys = self._providers.get(provider)
        if not keys:
            return _Lease(provider=provider, api_key=None, key_index=0)

        n = len(keys)
        start = self._cursor[provider]
        now_s = float(now_mono())

        for offset in range(n):
            idx = (start + offset) % n
            k = keys[idx]
            if self._is_usable_now(k, now_s):
                k.last_used = now_s
                self._cursor[provider] = (idx + 1) % n
                return _Lease(provider=provider, api_key=k.api_key, key_index=idx)

        # All unusable: try to revive any DEAD key that's been idle long enough.
        for k in keys:
            if k.state == KeyState.DEAD and (now_s - k.last_used) > _DEAD_REVIVE_AFTER_S:
                log.info("KeyVault %s: auto-reviving stale DEAD key %d", provider, k.index)
                k.state = KeyState.COOLING
                k.state_until = now_s + 30.0
                k.consecutive_failures = 0
                return _Lease(provider=provider, api_key=k.api_key, key_index=k.index)

        # GOD-LEVEL FIX: Fail fast instead of returning a DEAD key
        raise ClassifiedError(
            ErrorClass.AUTH_EXHAUSTED, f"No usable keys available for provider {provider}"
        )

    def report(
        self,
        lease: KeyLease,
        error: ErrorClass | None,
        retry_after: Duration | None,
    ) -> None:
        if self._public.get(lease.provider, False):
            return
        keys = self._providers.get(lease.provider)
        if not keys or lease.key_index >= len(keys):
            return
        k = keys[lease.key_index]
        now_s = float(now_mono())

        if error is None:
            k.consecutive_failures = 0
            if k.state in (KeyState.COOLING, KeyState.EXHAUSTED):
                k.state = KeyState.ACTIVE
                k.state_until = 0.0
            return

        if not error.is_permanent and not error.is_transient and not error.is_content_policy:
            # Capability mismatch — not the key's fault.
            return

        # Model-scoped (or free-tier) rate limits must NOT kill the provider key.
        # Example: Kilo/OpenRouter `limit_rpm/cohere/north-mini-code` is per-model
        # demand throttling. Exhausting the only KILO_API_KEY here made every
        # other Kilo free model fail with auth_exhausted until cooldown ended.
        # Rate headroom is applied by RateLimiter.force_rate_limited(model=…);
        # the route circuit opens on that RouteKey only.
        if error == ErrorClass.RATE_LIMITED:
            log.info(
                "KeyVault %s: ignoring RATE_LIMITED on key %d (model-scoped; "
                "key stays ACTIVE, route/rate layer handles cooldown)",
                lease.provider,
                k.index,
            )
            return

        k.consecutive_failures += 1

        if error in {
            ErrorClass.AUTH_INVALID,
            ErrorClass.PAYMENT_REQUIRED,
            ErrorClass.AUTH_EXHAUSTED,
            ErrorClass.PROVIDER_BLOCKED,
        }:
            if k.consecutive_failures >= _MAX_CONSEC_FAILURES_TO_KILL:
                k.state = KeyState.DEAD
                k.state_until = 0.0
                log.error("KeyVault %s: key %d -> DEAD (%s)", lease.provider, k.index, error.value)
            else:
                k.state = KeyState.COOLING
                k.state_until = now_s + _EXHAUSTED_DEFAULT_S
            return

        if error in {ErrorClass.TIMEOUT, ErrorClass.CONNECTION, ErrorClass.UPSTREAM_5XX}:
            k.state = KeyState.COOLING
            k.state_until = now_s + _COOLING_DEFAULT_S

    def usable_count(self, provider: ProviderName) -> int:
        if self._public.get(provider, False):
            return 1
        keys = self._providers.get(provider, [])
        now_s = float(now_mono())
        return sum(1 for k in keys if self._is_usable_now(k, now_s))

    # ----- Internals -----------------------------------------------------

    @staticmethod
    def _is_usable_now(k: _Key, now_s: float) -> bool:
        if k.state == KeyState.DEAD:
            return False
        if k.state == KeyState.ACTIVE:
            return True
        # COOLING or EXHAUSTED: check expiry
        if k.state_until and now_s >= k.state_until:
            k.state = KeyState.ACTIVE
            k.state_until = 0.0
            k.consecutive_failures = 0
            return True
        return False

    def snapshot(self) -> dict[ProviderName, list[dict[str, object]]]:
        out: dict[ProviderName, list[dict[str, object]]] = {}
        now_s = float(now_mono())
        for prov, keys in self._providers.items():
            out[prov] = [
                {
                    "index": k.index,
                    "state": k.state.value,
                    "state_until_s": max(0.0, k.state_until - now_s) if k.state_until else 0.0,
                    "consecutive_failures": k.consecutive_failures,
                }
                for k in keys
            ]
        return out
