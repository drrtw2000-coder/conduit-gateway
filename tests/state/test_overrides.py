"""Tests for OverrideStore."""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import yaml

from kernel.identity import RouteKey
from kernel.types import Capability
from state.overrides import OverrideStore


class TestOverrideStore:
    def test_empty_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = OverrideStore(Path(tmp) / "overrides.yaml")
            assert store.all() == {}
            assert store.get(RouteKey("p:m")) is None

    def test_grant_capability(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = OverrideStore(Path(tmp) / "overrides.yaml")
            route = RouteKey("test_provider:test_model")
            result = asyncio.run(store.grant(route, Capability.TOOLS))
            assert result.add == Capability.TOOLS
            assert result.remove == Capability.NONE

            # Re-read from disk
            store2 = OverrideStore(Path(tmp) / "overrides.yaml")
            override = store2.get(route)
            assert override is not None
            assert override.add == Capability.TOOLS

    def test_revoke_capability(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = OverrideStore(Path(tmp) / "overrides.yaml")
            route = RouteKey("test_provider:test_model")
            result = asyncio.run(store.revoke(route, Capability.JSON_SCHEMA))
            assert result.remove == Capability.JSON_SCHEMA

            # Re-read
            store2 = OverrideStore(Path(tmp) / "overrides.yaml")
            override = store2.get(route)
            assert override is not None
            assert Capability.JSON_SCHEMA in override.remove

    def test_grant_then_revoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = OverrideStore(Path(tmp) / "overrides.yaml")
            route = RouteKey("test_provider:test_model")
            asyncio.run(store.grant(route, Capability.TOOLS))
            asyncio.run(store.revoke(route, Capability.TOOLS))
            override = store.get(route)
            assert override is not None
            assert override.add == Capability.NONE
            assert override.remove == Capability.TOOLS

    def test_persistence_across_restarts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "overrides.yaml"
            store = OverrideStore(path)
            route = RouteKey("p:m")
            asyncio.run(store.grant(route, Capability.TOOLS))
            asyncio.run(store.revoke(route, Capability.JSON_SCHEMA))

            # New instance reads from same file
            store2 = OverrideStore(path)
            override = store2.get(route)
            assert override is not None
            assert override.add == Capability.TOOLS
            assert override.remove == Capability.JSON_SCHEMA

    def test_multiple_routes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = OverrideStore(Path(tmp) / "overrides.yaml")
            r1 = RouteKey("p1:m1")
            r2 = RouteKey("p2:m2")
            asyncio.run(store.grant(r1, Capability.TOOLS))
            asyncio.run(store.revoke(r2, Capability.JSON_SCHEMA))

            all_overrides = store.all()
            assert r1 in all_overrides
            assert r2 in all_overrides
            assert all_overrides[r1].add == Capability.TOOLS
            assert all_overrides[r2].remove == Capability.JSON_SCHEMA

    def test_atomic_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "overrides.yaml"
            store = OverrideStore(path)
            route = RouteKey("p:m")
            asyncio.run(store.grant(route, Capability.TOOLS))

            # Verify file is valid YAML
            content = path.read_text(encoding="utf-8")
            data = yaml.safe_load(content)
            assert data is not None
            assert str(route) in data
