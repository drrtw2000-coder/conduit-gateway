from __future__ import annotations

import httpx

from effects.adapters.registry import AdapterRegistry


def test_adapter_registry_exposes_phase_one_adapters() -> None:
    registry = AdapterRegistry(httpx.AsyncClient(), {})

    assert registry.has("openai_compat")
    assert registry.has("anthropic")
    assert registry.has("gemini")


def test_adapter_registry_rejects_unknown_adapter() -> None:
    registry = AdapterRegistry(httpx.AsyncClient(), {})

    try:
        registry.get("missing")
    except KeyError as exc:
        assert "unknown adapter 'missing'" in str(exc)
    else:
        raise AssertionError("expected KeyError")
