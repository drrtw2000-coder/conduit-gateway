"""
Append-only event stream: hot ring buffer + rotating binary log file.

The ring buffer is what the dashboard's recent-events view reads.
The log file is for durability and offline analysis.

Writes are non-blocking (ring buffer push is lock-free single-writer).
The flush task runs on the background thread; it never stalls the
serving loop.
"""

from __future__ import annotations

import asyncio
import io
import logging
import struct
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from kernel.clock import now_wall
from kernel.concurrency import RingBuffer, spawn_task
from kernel.identity import RouteKey, TenantId

__all__ = ["Event", "EventStream"]


log = logging.getLogger(__name__)


_RING_CAPACITY: Final[int] = 2048
_MAX_FILE_BYTES: Final[int] = 64 * 1024 * 1024

# Binary frame format version. Bump when the serialization layout changes so
# readers can detect and handle legacy/unknown formats.
_FORMAT_VERSION: Final[int] = 1


@dataclass(frozen=True, slots=True)
class Event:
    ts: float
    kind: str
    route: RouteKey | None
    tenant: TenantId | None
    payload: bytes


class EventStream:
    def __init__(self, log_path: Path) -> None:
        self._log_path = log_path
        self._ring: RingBuffer[Event] = RingBuffer(_RING_CAPACITY)
        self._buffer: list[Event] = []
        self._lock = asyncio.Lock()
        self._stopped = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._fh: io.BufferedWriter | None = None
        self._bytes_written = 0

    async def open(self) -> None:
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        # C8: open + size in a single thread to avoid the exists()→stat()
        # TOCTOU window, and account for pre-existing bytes BEFORE any
        # append so a freshly-restarted stream does not rotate on its
        # first batch.
        self._fh, self._bytes_written = await asyncio.to_thread(self._open_and_size_sync)
        if self._bytes_written > _MAX_FILE_BYTES:
            await asyncio.to_thread(self._rotate_sync)
        self._task = spawn_task(self._flush_loop(), name="event-stream-flush")

    def _open_and_size_sync(self) -> tuple[io.BufferedWriter, int]:
        try:
            size = self._log_path.stat().st_size
        except FileNotFoundError:
            size = 0
        return open(self._log_path, "ab"), size

    async def close(self) -> None:
        self._stopped.set()
        if self._task is not None:
            await asyncio.gather(self._task, return_exceptions=True)
        await self._flush_pending()
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def append(self, event: Event) -> None:
        self._ring.push(event)
        self._buffer.append(event)

    def recent(self) -> list[Event]:
        return self._ring.snapshot()

    async def _flush_loop(self) -> None:
        while not self._stopped.is_set():
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._stopped.wait(), timeout=0.5)
            try:
                await self._flush_pending()
            except Exception as exc:
                log.error("event stream flush failed: %s", exc)

    async def _flush_pending(self) -> None:
        if not self._buffer or self._fh is None:
            return
        async with self._lock:
            batch, self._buffer = self._buffer, []
        # Write in a thread to avoid blocking the loop on disk.
        await asyncio.to_thread(self._write_batch_sync, batch)
        if self._bytes_written > _MAX_FILE_BYTES:
            await asyncio.to_thread(self._rotate_sync)

    def _write_batch_sync(self, batch: list[Event]) -> None:
        if self._fh is None:
            return
        for evt in batch:
            line = self._serialize(evt)
            self._fh.write(line)
            self._bytes_written += len(line)
        self._fh.flush()

    def _rotate_sync(self) -> None:
        if self._fh is None:
            return
        self._fh.close()
        rotated = self._log_path.with_suffix(f".{int(now_wall())}.log")
        self._log_path.rename(rotated)
        self._fh = self._open_sync()
        self._bytes_written = 0

    def _open_sync(self) -> io.BufferedWriter:
        return open(self._log_path, "ab")

    @staticmethod
    def _serialize(evt: Event) -> bytes:
        # Compact binary frame: [4-byte length] [body]
        # body = [version byte][timestamp][kind][route][tenant][payload]
        kind_b = evt.kind.encode()
        route_b = (str(evt.route) if evt.route else "").encode()
        tenant_b = (str(evt.tenant) if evt.tenant else "").encode()
        body = (
            struct.pack(">B", _FORMAT_VERSION)
            + struct.pack(">d", evt.ts)
            + struct.pack(">H", len(kind_b))
            + kind_b
            + struct.pack(">H", len(route_b))
            + route_b
            + struct.pack(">H", len(tenant_b))
            + tenant_b
            + struct.pack(">I", len(evt.payload))
            + evt.payload
        )
        return struct.pack(">I", len(body)) + body
