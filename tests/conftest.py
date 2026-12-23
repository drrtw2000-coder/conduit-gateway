"""Shared fakes for orchestration/state unit tests. No network, no real clock waits."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import AsyncIterator

from kernel.types import NormalizedChunk


class FakeBudgets:
    """Captures budgets.report(...) calls made by StreamMultiplexer.wrap."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def report(self, lease, **kwargs) -> None:
        self.calls.append(kwargs)

    @property
    def last(self) -> dict | None:
        return self.calls[-1] if self.calls else None


class FakeState:
    def __init__(self) -> None:
        self.budgets = FakeBudgets()


def fake_lease():
    return SimpleNamespace(api_key="k", key_index=0, provider="Groq")


async def upstream_from(chunks: list[NormalizedChunk]) -> AsyncIterator[NormalizedChunk]:
    for c in chunks:
        yield c


def run(coro):
    return asyncio.run(coro)
