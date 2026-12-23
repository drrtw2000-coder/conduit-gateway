"""Wave 3 — C8: event-stream open TOCTOU + oversized file rotation."""

from __future__ import annotations

from pathlib import Path

import pytest

from state.persistence import event_stream as es_mod
from state.persistence.event_stream import EventStream


@pytest.fixture
def log_path(tmp_path: Path) -> Path:
    return tmp_path / "events.log"


async def test_open_handles_missing_file(tmp_path: Path, log_path: Path) -> None:
    stream = EventStream(log_path)
    await stream.open()
    try:
        assert stream._fh is not None
        assert stream._bytes_written == 0
        assert log_path.exists()
    finally:
        await stream.close()


async def test_open_accounts_for_pre_existing_size(tmp_path: Path, log_path: Path) -> None:
    log_path.write_bytes(b"x" * 1024)
    stream = EventStream(log_path)
    await stream.open()
    try:
        assert stream._bytes_written == 1024
    finally:
        await stream.close()


async def test_open_rotates_oversized_file(
    tmp_path: Path, log_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-seeding a file larger than _MAX_FILE_BYTES must cause open() to
    rotate immediately so the new stream starts empty (not pre-stuffed)."""
    # Tighten the cap so we can pre-seed a file that's "too big" deterministically.
    monkeypatch.setattr(es_mod, "_MAX_FILE_BYTES", 64)
    log_path.write_bytes(b"y" * 256)  # 4x the cap
    stream = EventStream(log_path)
    await stream.open()
    try:
        assert stream._bytes_written == 0
        # A rotated sibling should exist
        siblings = [p for p in tmp_path.iterdir() if p.suffix == ".log" and p != log_path]
        assert siblings, "expected a rotated .ts.log sibling"
    finally:
        await stream.close()


async def test_open_uses_to_thread_for_file_open(
    tmp_path: Path, log_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The size + open pair must happen inside a single to_thread call so
    there is no exists()→stat() TOCTOU between them. We assert by
    monkeypatching asyncio.to_thread to count invocations on the open path."""
    calls: list[tuple] = []

    real_to_thread = es_mod.asyncio.to_thread

    def counting_to_thread(func, *args, **kwargs):
        calls.append((func.__name__,))
        return real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(es_mod.asyncio, "to_thread", counting_to_thread)
    stream = EventStream(log_path)
    await stream.open()
    try:
        names = [n for (n,) in calls]
        # Expect at least one _open_and_size_sync and no raw _open_sync.
        assert "_open_and_size_sync" in names
        assert "_open_sync" not in names
    finally:
        await stream.close()
