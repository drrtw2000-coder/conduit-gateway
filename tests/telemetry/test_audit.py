from __future__ import annotations

from kernel.identity import TenantId
from telemetry.audit import AuditLog, verify_audit_log


async def test_audit_log_detects_tampering(tmp_path) -> None:
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)

    await log.record(TenantId("admin"), "grant", "route:A/m", {}, {"enabled": True})
    assert verify_audit_log(path) is True

    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0x01
    path.write_bytes(data)

    assert verify_audit_log(path) is False
