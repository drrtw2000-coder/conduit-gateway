import logging
import logging.handlers
import queue
import sys
import time
from pathlib import Path
from typing import Any

import orjson

from telemetry.context import get_context  # Import your context getter

__all__ = ["ContextQueueHandler", "StructuredJSONFormatter", "configure_structured_logging"]

# Log file lives at the project root. P8/H2: RotatingFileHandler — append
# across restarts, 64 MiB per file, 5 backups (server.log.1 .. server.log.5).
# NOTE: rotation is enforced by the handler; this file no longer truncates.
_LOG_FILE = Path(__file__).resolve().parent.parent / "server.log"


class ContextQueueHandler(logging.handlers.QueueHandler):
    """
    Captures contextvars in the caller's thread (the async event loop)
    and attaches them to the LogRecord before it crosses the thread boundary
    into the QueueListener.
    """

    def prepare(self, record: logging.LogRecord) -> logging.LogRecord:
        record = super().prepare(record)
        ctx = get_context()
        if ctx is not None:
            record.ctx_request_id = str(ctx.request_id)
            record.ctx_tenant = str(ctx.tenant)
            record.ctx_session = str(ctx.session)
            record.ctx_workload = ctx.workload.value if ctx.workload else None
            record.ctx_route = str(ctx.route) if ctx.route else None
        else:
            record.ctx_request_id = None
            record.ctx_tenant = None
            record.ctx_session = None
            record.ctx_workload = None
            record.ctx_route = None
        return record


class StructuredJSONFormatter(logging.Formatter):
    _EXCLUDED = frozenset(
        {
            "args",
            "created",
            "exc_info",
            "exc_text",
            "filename",
            "funcName",
            "levelname",
            "levelno",
            "lineno",
            "module",
            "msecs",
            "msg",
            "message",
            "name",
            "pathname",
            "process",
            "processName",
            "relativeCreated",
            "stack_info",
            "thread",
            "threadName",
            # Add our custom context attributes to excluded so they don't leak as raw kwargs
            "ctx_request_id",
            "ctx_tenant",
            "ctx_session",
            "ctx_workload",
            "ctx_route",
        }
    )

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
            + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }

        # Read from record attributes (attached by ContextQueueHandler)
        # or fall back to get_context() for direct/non-queued formatters
        request_id = getattr(record, "ctx_request_id", None)
        tenant = getattr(record, "ctx_tenant", None)
        session = getattr(record, "ctx_session", None)
        workload = getattr(record, "ctx_workload", None)
        route = getattr(record, "ctx_route", None)

        if request_id is None:
            ctx = get_context()
            if ctx is not None:
                request_id = str(ctx.request_id)
                tenant = str(ctx.tenant)
                session = str(ctx.session)
                workload = ctx.workload.value if ctx.workload else None
                route = str(ctx.route) if ctx.route else None

        if request_id is not None:
            payload["request_id"] = request_id
            payload["tenant"] = tenant
            payload["session"] = session
            if workload is not None:
                payload["workload"] = workload
            if route is not None:
                payload["route"] = route

        if record.exc_info and record.exc_info[0] is not None:
            payload["exc_type"] = record.exc_info[0].__name__
            payload["exc_msg"] = str(record.exc_info[1])

        for key, value in record.__dict__.items():
            if key not in payload and key not in self._EXCLUDED:
                payload[key] = value

        # orjson returns bytes, StreamHandler expects str
        return orjson.dumps(payload, default=str).decode("utf-8")


def configure_structured_logging(level: int = logging.INFO, *, enabled: bool = True) -> None:
    if not enabled:
        return

    root = logging.getLogger()
    root.setLevel(level)

    for h in list(root.handlers):
        root.removeHandler(h)

    log_queue = queue.Queue(-1)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(StructuredJSONFormatter())

    # File handler — rotating, append across restarts (no truncation), 64 MiB × 5
    file_handler = logging.handlers.RotatingFileHandler(
        _LOG_FILE,
        mode="a",  # append across restarts (no more truncation)
        maxBytes=64 * 1024 * 1024,  # 64 MiB per file
        backupCount=5,  # server.log.1 .. .5
        encoding="utf-8",
    )
    file_handler.setFormatter(StructuredJSONFormatter())

    listener = logging.handlers.QueueListener(
        log_queue, stream_handler, file_handler, respect_handler_level=True
    )
    listener.start()

    # Attach the listener to the root logger so we can gracefully stop it on shutdown
    root._queue_listener = listener  # type: ignore

    # Use our custom ContextQueueHandler instead of the standard one
    queue_handler = ContextQueueHandler(log_queue)
    root.addHandler(queue_handler)

    for noisy in ("httpx", "httpcore", "asyncio", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
