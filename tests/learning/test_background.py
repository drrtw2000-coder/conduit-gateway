"""Tests for BackgroundLoop."""

from __future__ import annotations

import asyncio

import pytest

from ops.background import BackgroundLoop


@pytest.mark.asyncio
async def test_background_submit_and_execute() -> None:
    bg = BackgroundLoop()
    await bg.start()

    results: list[str] = []

    async def task(name: str) -> None:
        results.append(name)

    bg.submit(task("hello"), name="test-task")
    await asyncio.sleep(0.1)
    assert "hello" in results
    await bg.stop()


@pytest.mark.asyncio
async def test_background_clean_shutdown() -> None:
    bg = BackgroundLoop()
    await bg.start()

    async def slow_task() -> None:
        await asyncio.sleep(10)

    bg.submit(slow_task(), name="slow")
    await bg.stop()
    # Should not hang
    assert True


@pytest.mark.asyncio
async def test_background_not_started_raises() -> None:
    bg = BackgroundLoop()
    try:
        bg.submit(asyncio.sleep(0), name="fail")
        assert False, "Should have raised"
    except RuntimeError:
        assert True
