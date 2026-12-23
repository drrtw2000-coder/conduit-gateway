"""P8/P1 — SSE/NDJSON orjson wire compatibility.

Golden contract: `edge.frontends._sse` output must be framed identically to
the previous stdlib implementation and semantically identical (parse-equal)
JSON. orjson's compact separators and UTF-8-native output are client-visible
whitespace/escaping differences only — every JSON consumer parses them equal.
"""

from __future__ import annotations

import json
from typing import Any

from edge.frontends import _sse

CHUNK: dict[str, Any] = {
    "id": "chatcmpl-abc123",
    "object": "chat.completion.chunk",
    "created": 1757077000,
    "model": "openai/gpt-4o-mini",
    "choices": [{"index": 0, "delta": {"content": "héllo — wörld ✓"}, "finish_reason": None}],
}


class TestSseWireCompat:
    def test_data_framing_identical(self) -> None:
        stdlib = f"data: {json.dumps(CHUNK)}\n\n"
        ours = _sse.sse_data(CHUNK)
        assert ours.startswith("data: ")
        assert ours.endswith("\n\n")
        assert ours.count("\n") == stdlib.count("\n")

    def test_event_framing_identical(self) -> None:
        stdlib = f"event: message_start\ndata: {json.dumps(CHUNK)}\n\n"
        ours = _sse.sse_event("message_start", CHUNK)
        assert ours.startswith("event: message_start\ndata: ")
        assert ours.endswith("\n\n")
        assert ours.count("\n") == stdlib.count("\n")

    def test_semantically_equal_to_stdlib(self) -> None:
        ours = _sse.sse_data(CHUNK)
        parsed_ours = json.loads(ours.removeprefix("data: "))
        parsed_stdlib = json.loads(json.dumps(CHUNK))
        assert parsed_ours == parsed_stdlib

    def test_key_order_preserved(self) -> None:
        ours = _sse.sse_data(CHUNK)
        body = ours.removeprefix("data: ")
        keys = list(json.loads(body).keys())
        assert keys == list(CHUNK.keys())  # orjson preserves insertion order

    def test_null_finish_reason_serializes(self) -> None:
        ours = _sse.sse_data(CHUNK)
        assert '"finish_reason":null' in ours

    def test_non_ascii_is_valid_utf8_json(self) -> None:
        ours = _sse.sse_data(CHUNK)
        body = ours.removeprefix("data: ").removesuffix("\n\n")
        body.encode("utf-8")  # must be decodable UTF-8 (no mojibake)
        assert (
            json.loads(body)["choices"][0]["delta"]["content"]
            == CHUNK["choices"][0]["delta"]["content"]
        )

    def test_ndjson_frame(self) -> None:
        payload = {"model": "m", "done": True, "done_reason": "stop"}
        line = f"{_sse.dumps(payload)}\n"
        assert line.endswith("\n")
        assert json.loads(line) == payload
