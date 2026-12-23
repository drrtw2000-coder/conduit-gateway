"""
Capability override store.

Routes have base capabilities resolved from capabilities.yaml. Overrides
live in a separate store that the RouteRegistry applies at read time.

The store persists to a YAML file for durability across restarts.
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import yaml

from kernel.identity import RouteKey
from kernel.types import Capability

__all__ = ["CapabilityOverride", "OverrideStore", "load_override_store"]


log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CapabilityOverride:
    route: RouteKey
    add: Capability = Capability.NONE
    remove: Capability = Capability.NONE


class OverrideStore:
    """Persistent capability override store backed by YAML."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._overrides: dict[RouteKey, CapabilityOverride] = {}
        self._lock = asyncio.Lock()
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            log.info("No override store at %s; starting empty", self._path)
            return
        raw = yaml.safe_load(self._path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid override store format: {self._path}")
        for key_str, data in raw.items():
            route_key = RouteKey(key_str)
            if not isinstance(data, dict):
                continue
            adds = Capability.parse(data.get("add", []))
            removes = Capability.parse(data.get("remove", []))
            self._overrides[route_key] = CapabilityOverride(
                route=route_key,
                add=adds,
                remove=removes,
            )

    def get(self, route: RouteKey) -> CapabilityOverride | None:
        return self._overrides.get(route)

    async def grant(self, route: RouteKey, cap: Capability) -> CapabilityOverride:
        """Grant a capability to a route. Returns the updated override."""
        async with self._lock:
            existing = self._overrides.get(route, CapabilityOverride(route=route))
            new_override = CapabilityOverride(
                route=route,
                add=existing.add | cap,
                remove=existing.remove & ~cap,  # remove from remove set if present
            )
            self._overrides[route] = new_override
            self._persist()
            return new_override

    async def revoke(self, route: RouteKey, cap: Capability) -> CapabilityOverride:
        """Revoke a capability from a route. Returns the updated override."""
        async with self._lock:
            existing = self._overrides.get(route, CapabilityOverride(route=route))
            new_override = CapabilityOverride(
                route=route,
                add=existing.add & ~cap,  # remove from add set if present
                remove=existing.remove | cap,
            )
            self._overrides[route] = new_override
            self._persist()
            return new_override

    def all(self) -> Mapping[RouteKey, CapabilityOverride]:
        return dict(self._overrides)

    async def replace(self, override: CapabilityOverride) -> None:
        async with self._lock:
            self._overrides[override.route] = override
            self._persist()

    def _serialize(self) -> dict[str, dict[str, list[str]]]:
        out: dict[str, dict[str, list[str]]] = {}
        for route_key, override in self._overrides.items():
            entry: dict[str, list[str]] = {}
            if override.add != Capability.NONE:
                entry["add"] = [
                    str(c.name)
                    for c in Capability
                    if c != Capability.NONE and (override.add.value & c.value) == c.value
                ]
            if override.remove != Capability.NONE:
                entry["remove"] = [
                    str(c.name)
                    for c in Capability
                    if c != Capability.NONE and (override.remove.value & c.value) == c.value
                ]
            if entry:
                out[str(route_key)] = entry
        return out

    def _persist(self) -> None:
        """Atomically write overrides to YAML."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        data = self._serialize()
        fd, tmp_name = tempfile.mkstemp(
            prefix=".overrides-",
            suffix=".yaml",
            dir=self._path.parent,
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp:
                yaml.dump(data, tmp, default_flow_style=False)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_name, self._path)
        except Exception:
            log.exception("Failed to persist override store")
            with suppress(OSError):
                os.unlink(tmp_name)
            raise


def load_override_store(overrides_dir: Path) -> OverrideStore:
    """Load or create an override store from the given directory."""
    path = overrides_dir / "capability_overrides.yaml"
    return OverrideStore(path)
