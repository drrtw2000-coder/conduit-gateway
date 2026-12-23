from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
from contextlib import suppress
from pathlib import Path
from typing import Iterator

from kernel.clock import now_wall
from kernel.identity import TenantId

__all__ = ["AuditLog", "verify_audit_log"]

log = logging.getLogger(__name__)


class AuditLog:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._last_hash = "0" * 64
        self._seq = 0
        self._resume()

    async def record(
        self,
        actor: TenantId,
        action: str,
        target: str,
        before: dict[str, object],
        after: dict[str, object],
    ) -> None:
        self._seq += 1
        ts = now_wall()
        payload: dict[str, object] = {
            "seq": self._seq,
            "ts": ts,
            "actor": str(actor),
            "action": action,
            "target": target,
            "before": before,
            "after": after,
            "prev_hash": self._last_hash,
        }
        payload["hash"] = self._hash_payload(payload)
        line = json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n"
        await asyncio.to_thread(self._write_sync, line)
        self._last_hash = str(payload["hash"])
        log.info("audit mutation recorded", extra={"action": action, "target": target})

    def _write_sync(self, line: str) -> None:
        with self._path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            with suppress(OSError):
                os.fsync(f.fileno())

    def verify(self) -> bool:
        return verify_audit_log(self._path)

    def entries(self) -> Iterator[dict[str, object]]:
        if not self._path.exists():
            return
        with self._path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

    def _resume(self) -> None:
        if not self._path.exists():
            return
        with self._path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                    self._last_hash = str(entry["hash"])
                    self._seq = int(entry["seq"])
                except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                    continue

    @staticmethod
    def _hash_payload(payload: dict[str, object]) -> str:
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_audit_log(path: Path) -> bool:
    if not path.exists():
        return True
    expected_prev = "0" * 64
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            entry = json.loads(line)
            if entry.get("prev_hash") != expected_prev:
                return False
            payload = {k: v for k, v in entry.items() if k != "hash"}
            if AuditLog._hash_payload(payload) != entry.get("hash"):
                return False
            expected_prev = str(entry["hash"])
    return True
