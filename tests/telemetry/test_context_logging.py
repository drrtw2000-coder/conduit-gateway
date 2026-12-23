from __future__ import annotations

import json
import logging
from io import StringIO

from kernel.identity import RequestId, SessionId, TenantId
from kernel.types import WorkloadClass
from telemetry.context import RequestContext, clear_context, set_context
from telemetry.logging import StructuredJSONFormatter


def test_structured_json_formatter_injects_request_context() -> None:
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(StructuredJSONFormatter())
    logger = logging.getLogger("telemetry.test")
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    token = set_context(
        RequestContext(
            request_id=RequestId("01J0TEST000000000000000000"),
            tenant=TenantId("tenant-a"),
            session=SessionId("session-a"),
            workload=WorkloadClass.CHAT,
        )
    )
    try:
        logger.info("hello %s", "world", extra={"latency_ms": 3})
    finally:
        clear_context(token)

    payload = json.loads(stream.getvalue())
    assert payload["msg"] == "hello world"
    assert payload["request_id"] == "01J0TEST000000000000000000"
    assert payload["tenant"] == "tenant-a"
    assert payload["workload"] == "chat"
    assert payload["latency_ms"] == 3
