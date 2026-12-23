from __future__ import annotations

from typing import Any, cast

from starlette.responses import Response
from starlette.types import ASGIApp, Receive, Scope, Send

from kernel.clock import deadline_in, duration
from kernel.identity import new_request_id


class _PayloadTooLarge(Exception):
    pass


class BlastDoorMiddleware:
    def __init__(self, app: ASGIApp, max_body_bytes: int, default_timeout_s: float) -> None:
        self.app = app
        self.max_body = max_body_bytes
        self.default_timeout = default_timeout_s

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" and scope["type"] != "websocket":
            await self.app(scope, receive, send)
            return

        scope.setdefault("state", {})
        scope["state"]["request_id"] = new_request_id()

        headers = _headers(scope.get("headers", []))
        timeout_s = self.default_timeout
        raw_timeout = headers.get(b"x-conduit-timeout")
        if raw_timeout is not None:
            timeout_s = _parse_timeout(raw_timeout, self.default_timeout)
        scope["state"]["deadline"] = deadline_in(duration(timeout_s))

        if scope["type"] == "websocket":
            await self.app(scope, receive, send)
            return

        content_length = headers.get(b"content-length")
        if content_length is not None and _content_length_exceeds(content_length, self.max_body):
            await self._reject_413(scope, receive, send)
            return

        received_bytes = 0
        rejected = False
        response_started = False

        async def counting_receive() -> dict[str, Any]:
            nonlocal received_bytes, rejected
            message = cast(dict[str, Any], await receive())
            if message.get("type") == "http.request":
                body = message.get("body", b"")
                if isinstance(body, (bytes, bytearray)):
                    received_bytes += len(body)
                if received_bytes > self.max_body and not rejected:
                    rejected = True
                    raise _PayloadTooLarge
            return message

        async def tracking_send(message: dict[str, Any]) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, counting_receive, tracking_send)
        except _PayloadTooLarge:
            # If the app already started streaming a response we cannot send
            # a 413 — attempting to would raise "Response already started".
            # In that case the connection is simply truncated, which is the
            # best available signal to an oversized-body client.
            if not response_started:
                await self._reject_413(scope, receive, send)

    async def _reject_413(self, scope: Scope, receive: Receive, send: Send) -> None:
        response = Response(
            content="Payload Too Large",
            status_code=413,
            headers={"Connection": "close"},
        )
        await response(scope, receive, send)


def _headers(raw_headers: list[tuple[bytes, bytes]]) -> dict[bytes, bytes]:
    out: dict[bytes, bytes] = {}
    for name, value in raw_headers:
        out[name.lower()] = value
    return out


def _parse_timeout(raw_timeout: bytes, default_timeout_s: float) -> float:
    try:
        timeout_s = float(raw_timeout.decode("ascii"))
    except ValueError:
        return default_timeout_s
    return min(default_timeout_s, max(1.0, timeout_s))


def _content_length_exceeds(raw_length: bytes, max_body: int) -> bool:
    try:
        return int(raw_length.decode("ascii")) > max_body
    except ValueError:
        return False
