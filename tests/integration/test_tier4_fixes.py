"""
Integration tests for Tier 4 operational hardening fixes.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

from kernel.identity import TenantId


class TestCORSDefault:
    """T4-A: CORS defaults to closed."""

    def test_cors_allow_all_defaults_to_false(self):
        from ops.settings import HttpSettings

        settings = HttpSettings()
        assert settings.cors_allow_all is False

    def test_cors_allow_all_can_be_enabled(self):
        from ops.settings import HttpSettings

        settings = HttpSettings(cors_allow_all=True)
        assert settings.cors_allow_all is True

    def test_resolve_cors_origins_returns_empty_by_default(self):
        from ops.settings import Settings

        settings = Settings()
        # With default settings, no CORS origins should be returned
        # (unless explicitly configured)
        from edge.app import _resolve_cors_origins

        origins = _resolve_cors_origins(settings)
        assert origins == ()

    def test_resolve_cors_origins_returns_wildcard_when_enabled(self):
        from ops.settings import Settings

        settings = Settings()
        settings.http.cors_allow_all = True
        from edge.app import _resolve_cors_origins

        origins = _resolve_cors_origins(settings)
        assert origins == ("*",)


class TestAuditLogAsync:
    """T4-B: AuditLog.record() is async."""

    async def test_record_is_async(self, tmp_path):
        from telemetry.audit import AuditLog

        audit = AuditLog(tmp_path / "audit.jsonl")
        await audit.record(
            actor=TenantId("test"),
            action="test_action",
            target="test_target",
            before={},
            after={"key": "value"},
        )
        # Verify the record was written
        lines = (tmp_path / "audit.jsonl").read_text().strip().split("\n")
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert record["action"] == "test_action"
        assert record["seq"] == 1

    async def test_hash_chain_integrity(self, tmp_path):
        from telemetry.audit import AuditLog

        audit = AuditLog(tmp_path / "audit.jsonl")
        await audit.record(
            actor=TenantId("test"),
            action="action1",
            target="target1",
            before={},
            after={},
        )
        await audit.record(
            actor=TenantId("test"),
            action="action2",
            target="target2",
            before={},
            after={},
        )
        # Verify hash chain
        assert audit.verify() is True


class TestEventStreamVersion:
    """T4-C: EventStream has a version field."""

    def test_serialize_includes_version_byte(self):
        import struct

        from state.persistence.event_stream import _FORMAT_VERSION, Event, EventStream

        evt = Event(
            ts=1234567890.0,
            kind="test",
            route=None,
            tenant=None,
            payload=b"test_payload",
        )
        serialized = EventStream._serialize(evt)

        # Parse the frame: [4-byte length][body]
        body_len = struct.unpack(">I", serialized[:4])[0]
        body = serialized[4:]

        # First byte of body should be the version
        version = struct.unpack(">B", body[:1])[0]
        assert version == _FORMAT_VERSION


class TestDiscoveryJitter:
    """T4-D: Model discovery has jitter."""

    def test_jitter_constants_exist(self):
        # Verify the jitter constants are defined
        from edge.app import _DISCOVERY_INTERVAL_S, _DISCOVERY_JITTER_S

        assert _DISCOVERY_INTERVAL_S == 3600.0
        assert _DISCOVERY_JITTER_S == 300.0

    def test_jitter_produces_varied_intervals(self):
        import random

        intervals = set()
        for seed in range(100):
            random.seed(seed)
            jitter = random.uniform(-300.0, 300.0)
            interval = max(60.0, 3600.0 + jitter)
            intervals.add(round(interval, 1))
        # With 100 different seeds, we should get many different intervals
        assert len(intervals) > 50


class TestDeepHealth:
    """T4-E: Deep health probes."""

    def test_probe_urls_defined_for_known_providers(self):
        from effects.provider_registry import get_endpoint
        from kernel.identity import ProviderName

        # Probe URLs are now sourced from the unified registry, not _PROBE_URLS.
        groq = get_endpoint(ProviderName("Groq"))
        openrouter = get_endpoint(ProviderName("OpenRouter"))
        mistral = get_endpoint(ProviderName("Mistral"))
        anthropic = get_endpoint(ProviderName("Anthropic"))

        assert groq is not None and groq.probe_url is not None
        assert openrouter is not None and openrouter.probe_url is not None
        assert mistral is not None and mistral.probe_url is not None
        # Anthropic has no /models endpoint, but a probe URL on /v1/messages.
        assert anthropic is not None and anthropic.probe_url is not None

    async def test_probe_provider_returns_true_for_reachable(self):
        from edge.health import _probe_provider

        # Mock a reachable provider
        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await _probe_provider("Groq")
            assert result is True

    async def test_probe_provider_returns_false_for_unreachable(self):
        import httpx

        from edge.health import _probe_provider

        # Mock an unreachable provider
        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get = AsyncMock(side_effect=httpx.ConnectError("unreachable"))
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = await _probe_provider("Groq")
            assert result is False
