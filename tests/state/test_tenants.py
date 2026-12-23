"""Tests for state/tenants.py — policy loading and API-key extraction.

InMemoryTenantRegistry.load parses config/tenants.yaml. Each tenant entry may
declare an ``api_keys`` list; those keys are surfaced via tenant_keys() so the
admission middleware can resolve authenticated requests to their tenant.
"""

from __future__ import annotations

from kernel.identity import DEFAULT_TENANT, TenantId
from state.tenants import InMemoryTenantRegistry


def test_load_without_file_has_no_keys(tmp_path) -> None:
    reg = InMemoryTenantRegistry.load(tmp_path / "missing.yaml")
    assert reg.tenant_keys() == {}
    assert reg.policy(DEFAULT_TENANT) is not None


def test_load_parses_api_keys_and_policy(tmp_path) -> None:
    p = tmp_path / "tenants.yaml"
    p.write_text(
        "tenants:\n"
        "  tenant-a:\n"
        "    api_keys:\n"
        "      - key-a-111111111111111111111111\n"
        "    rpm_limit: 5\n"
        "    min_iq: 70\n",
        encoding="utf-8",
    )
    reg = InMemoryTenantRegistry.load(p)

    assert reg.tenant_keys() == {"key-a-111111111111111111111111": TenantId("tenant-a")}
    assert reg.policy(TenantId("tenant-a")).rpm_limit == 5
    assert reg.policy(TenantId("tenant-a")).min_iq == 70


def test_load_empty_tenants_is_noop(tmp_path) -> None:
    p = tmp_path / "tenants.yaml"
    p.write_text("tenants: {}\n", encoding="utf-8")
    reg = InMemoryTenantRegistry.load(p)
    assert reg.tenant_keys() == {}
