"""
TenantRegistry: tenant policies and usage tracking.

Policies are loaded from config/tenants.yaml. Usage tracking is in-memory
with daily reset at UTC midnight (or process restart).

A default tenant policy is restrictive: only public providers, low cost
ceiling, no session requirement. Authenticated tenants get their policies
from config.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from kernel.clock import now_wall
from kernel.identity import DEFAULT_TENANT, ProviderName, TenantId
from kernel.types import WorkloadClass

__all__ = ["InMemoryTenantRegistry", "TenantPolicy", "TenantUsage"]


log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TenantPolicy:
    allowed_providers: frozenset[ProviderName] | None
    blocked_providers: frozenset[ProviderName]
    allowed_workloads: frozenset[WorkloadClass]
    min_iq: int
    max_cost_per_request_usd: float
    max_cost_per_day_usd: float
    rpm_limit: int | None
    tpm_limit: int | None
    require_session_id: bool
    cache_scope: str
    retention_days: int
    audit_required: bool

    @classmethod
    def restrictive_default(cls) -> "TenantPolicy":
        return cls(
            allowed_providers=None,
            blocked_providers=frozenset(),
            allowed_workloads=frozenset(WorkloadClass),
            min_iq=0,
            max_cost_per_request_usd=0.10,
            max_cost_per_day_usd=5.00,
            rpm_limit=60,
            tpm_limit=200_000,
            require_session_id=False,
            cache_scope="tenant",
            retention_days=1,
            audit_required=False,
        )


@dataclass(frozen=True, slots=True)
class TenantUsage:
    requests_today: int
    tokens_today: int
    cost_today_usd: float
    # ARCHITECTURAL FIX: Expose minute-level metrics for RPM/TPM enforcement
    requests_this_minute: int = 0
    tokens_this_minute: int = 0


@dataclass(slots=True)
class _Usage:
    day_start: float
    requests_today: int = 0
    tokens_today: int = 0
    cost_today_usd: float = 0.0
    # ARCHITECTURAL FIX: Minute-level sliding window trackers
    minute_start: float = 0.0
    requests_this_minute: int = 0
    tokens_this_minute: int = 0


class InMemoryTenantRegistry:
    def __init__(self, policies: dict[TenantId, TenantPolicy]) -> None:
        self._policies = dict(policies)
        if DEFAULT_TENANT not in self._policies:
            self._policies[DEFAULT_TENANT] = TenantPolicy.restrictive_default()
        self._usage: dict[TenantId, _Usage] = {}
        # API keys parsed from tenants.yaml (tenant name -> api_keys list).
        self._tenant_keys: dict[str, TenantId] = {}

    @classmethod
    def load(cls, path: Path) -> "InMemoryTenantRegistry":
        if not path.exists():
            return cls({})
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        policies: dict[TenantId, TenantPolicy] = {}
        registry = cls(policies)
        for name, d in (data.get("tenants") or {}).items():
            registry._policies[TenantId(name)] = cls._parse_policy(d)
            for key in d.get("api_keys") or []:
                registry._tenant_keys[str(key)] = TenantId(name)
        return registry

    def tenant_keys(self) -> dict[str, TenantId]:
        """Mapping of API key -> tenant, parsed from config/tenants.yaml.

        Each tenant entry may declare an ``api_keys`` list; these keys are
        loaded by the admission middleware so authenticated requests resolve
        to their tenant instead of DEFAULT_TENANT.
        """
        return dict(self._tenant_keys)

    def register_shadow_tenant(self, tenant: TenantId) -> None:
        """Register a tenant with a permissive policy for shadow traffic."""
        self._policies[tenant] = TenantPolicy(
            allowed_providers=None,
            blocked_providers=frozenset(),
            allowed_workloads=frozenset(WorkloadClass),
            min_iq=0,
            max_cost_per_request_usd=float("inf"),
            max_cost_per_day_usd=float("inf"),
            rpm_limit=None,
            tpm_limit=None,
            require_session_id=False,
            cache_scope="global",
            retention_days=1,
            audit_required=False,
        )

    @staticmethod
    def _parse_policy(d: dict[str, Any]) -> TenantPolicy:
        ap = d.get("allowed_providers")
        return TenantPolicy(
            allowed_providers=frozenset(ProviderName(x) for x in ap) if ap else None,
            blocked_providers=frozenset(ProviderName(x) for x in d.get("blocked_providers", [])),
            allowed_workloads=frozenset(
                WorkloadClass(x)
                for x in d.get(
                    "allowed_workloads",
                    [w.value for w in WorkloadClass],
                )
            ),
            min_iq=int(d.get("min_iq", 0)),
            max_cost_per_request_usd=float(d.get("max_cost_per_request_usd", 1.0)),
            max_cost_per_day_usd=float(d.get("max_cost_per_day_usd", 100.0)),
            rpm_limit=int(d["rpm_limit"]) if "rpm_limit" in d else None,
            tpm_limit=int(d["tpm_limit"]) if "tpm_limit" in d else None,
            require_session_id=bool(d.get("require_session_id", False)),
            cache_scope=str(d.get("cache_scope", "tenant")),
            retention_days=int(d.get("retention_days", 1)),
            audit_required=bool(d.get("audit_required", False)),
        )

    # ----- Protocol contract --------------------------------------------

    def policy(self, tenant: TenantId) -> TenantPolicy:
        return self._policies.get(tenant, self._policies[DEFAULT_TENANT])

    def record_usage(self, tenant: TenantId, cost_usd: float, tokens: int) -> None:
        usage = self._usage.get(tenant)
        now_s = float(now_wall())
        day_start = _start_of_utc_day(now_s)

        # ARCHITECTURAL FIX: Calculate current minute boundary
        minute_start = now_s - (now_s % 60.0)

        if usage is None or usage.day_start != day_start:
            usage = _Usage(day_start=day_start, minute_start=minute_start)
            self._usage[tenant] = usage

        # Roll over minute counters if the minute boundary has crossed
        if usage.minute_start != minute_start:
            usage.minute_start = minute_start
            usage.requests_this_minute = 0
            usage.tokens_this_minute = 0

        usage.requests_today += 1
        usage.tokens_today += tokens
        usage.cost_today_usd += cost_usd

        usage.requests_this_minute += 1
        usage.tokens_this_minute += tokens

    def usage_today(self, tenant: TenantId) -> TenantUsage:
        usage = self._usage.get(tenant)
        now_s = float(now_wall())
        now_day = _start_of_utc_day(now_s)
        if usage is None or usage.day_start != now_day:
            return TenantUsage(0, 0, 0.0, 0, 0)

        minute_start = now_s - (now_s % 60.0)
        if usage.minute_start != minute_start:
            return TenantUsage(
                requests_today=usage.requests_today,
                tokens_today=usage.tokens_today,
                cost_today_usd=usage.cost_today_usd,
                requests_this_minute=0,
                tokens_this_minute=0,
            )

        return TenantUsage(
            requests_today=usage.requests_today,
            tokens_today=usage.tokens_today,
            cost_today_usd=usage.cost_today_usd,
            requests_this_minute=usage.requests_this_minute,
            tokens_this_minute=usage.tokens_this_minute,
        )

    def all_usage_today(self) -> Mapping[TenantId, TenantUsage]:
        now_day = _start_of_utc_day(float(now_wall()))
        return {
            tenant: self.usage_today(tenant)
            for tenant, usage in self._usage.items()
            if usage.day_start == now_day
        }


def _start_of_utc_day(epoch_s: float) -> float:
    return float(int(epoch_s) - (int(epoch_s) % 86_400))
