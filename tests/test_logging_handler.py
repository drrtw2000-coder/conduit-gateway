"""Guards 4.1: server.log must append + rotate, never truncate on restart."""

import logging.handlers

from telemetry.logging import configure_structured_logging


def test_file_handler_is_rotating_append(tmp_path, monkeypatch):
    # Point the module log file at a tmp path so the test doesn't touch server.log.
    import telemetry.logging as tlog

    monkeypatch.setattr(tlog, "_LOG_FILE", tmp_path / "server.log")

    configure_structured_logging(enabled=True)
    root = logging.getLogger()
    listener = getattr(root, "_queue_listener", None)
    assert listener is not None

    handlers = list(listener.handlers)
    rotating = [h for h in handlers if isinstance(h, logging.handlers.RotatingFileHandler)]
    assert rotating, "expected a RotatingFileHandler in the queue listener"
    fh = rotating[0]
    assert fh.mode == "a"
    assert fh.maxBytes == 64 * 1024 * 1024
    assert fh.backupCount == 5

    listener.stop()  # clean up the background thread we started
