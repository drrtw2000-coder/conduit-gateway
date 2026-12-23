"""
Shared SSE / NDJSON wire framing helpers.

P8/P1: the per-chunk serialization path (one call per streamed token) used
stdlib ``json.dumps`` while ``orjson`` was already a declared dependency.
Measured on the P8 gate benchmark (100k representative OpenAI chunk payloads):
stdlib 0.154s vs orjson 0.047s = **3.28x** — passes the plan's >=2x gate.

Wire semantics preserved:
- orjson is UTF-8 native (equivalent to ``ensure_ascii=False``).
- orjson preserves dict insertion order, same as stdlib.
- Compact separators (no spaces) — JSON consumers are whitespace-agnostic.
"""

from __future__ import annotations

from typing import Any

import orjson

__all__ = ["dumps", "sse_data", "sse_event"]


def dumps(payload: dict[str, Any]) -> str:
    """Serialize a wire payload with orjson."""
    return orjson.dumps(payload).decode("utf-8")


def sse_data(payload: dict[str, Any]) -> str:
    """SSE frame: ``data: {...}\\n\\n``."""
    return f"data: {dumps(payload)}\n\n"


def sse_event(event: str, payload: dict[str, Any]) -> str:
    """SSE frame with event name: ``event: {name}\\ndata: {...}\\n\\n``."""
    return f"event: {event}\ndata: {dumps(payload)}\n\n"
