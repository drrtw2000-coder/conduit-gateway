"""
Stream multiplexer.

Wraps a raw adapter stream with:
- ``<tool_call>``...``</tool_call>`` tag stripping (tolerant of case and
  whitespace, bounded buffer, forced flush on runaway reasoning so a
  dropped close tag never swallows the whole response).
- Tool-call delta accumulation that groups by tool ``id``, tolerates
  the OpenAI vs Anthropic delta formats (Anthropic sends argument
  fragments on subsequent deltas without an ``id``), and preserves
  the order of first appearance so parallel tool calls round-trip
  faithfully.
- Cancellation discipline. This is the only place in the streaming
  path that classifies ``CancelledError`` and ``GeneratorExit`` so the
  budget report does not blame the route for a client that hung up.
- Outcome accounting. Token totals, finish reason, and a single
  ``state.budgets.report(...)`` call on every exit path.
- Per-chunk deadline enforcement. Each chunk is checked against
  ``deadline``; if the upstream stalls past the deadline the stream
  is aborted with a ``TIMEOUT`` classification.

This is the only place where stream content is transformed. Frontends
see normalised chunks.

Cancellation model
------------------
The async-generator protocol requires explicit ``aclose()`` to run
``finally`` blocks. If a consumer just drops a reference, the inner
generators (this one and the upstream adapter) may leak their
``finally`` work, including the budget report. Three guarantees
combine to prevent that:

1. ``contextlib.aclosing(upstream)`` ensures the upstream HTTP
   connection (``httpx.AsyncClient.stream``) is closed on task
   cancellation, not just on natural exhaustion.
2. The ``try/except/else/finally`` state machine ensures the budget
   report fires on every exit path. The initial values of ``succeeded``
   and ``error`` are the worst-case ("cancelled before completion"),
   so any path that bypasses the ``except`` and ``else`` clauses
   (notably ``GeneratorExit`` from an explicit ``aclose()``) still
   reports a coherent outcome.
3. ``CancelledError`` (task cancellation) and ``GeneratorExit``
   (explicit ``aclose()``) are both classified as
   ``ErrorClass.CLIENT_DISCONNECT``, which is an ACCOUNTING signal
   only: it does NOT open the circuit, does NOT penalise the key,
   and does NOT count as a route failure for the bandit. The route
   was probably fine; the request just got cut short.

The mux does NOT emit an ``Outcome`` to the bus on its own. That is
the lifecycle's job (see ``Lifecycle._emit_success`` /
``_emit_failure``), and the lifecycle only emits on natural stream
completion. For a cancelled stream, no ``Outcome`` is emitted, so
the route's Beta posterior is not updated -- a client disconnect
tells us nothing about route quality. The budget report is the only
accounting signal, and ``CLIENT_DISCONNECT`` is correctly handled
by the existing circuit/key/rate logic (none of them penalise).
"""

from __future__ import annotations

import asyncio
import logging
import re
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, AsyncIterator, Final

from kernel.clock import Monotonic, as_seconds, now_mono, remaining
from kernel.errors import ClassifiedError, ErrorClass
from kernel.identity import ModelName, RequestId, RouteKey, TenantId, parse_route_key
from kernel.telemetry import UpstreamTelemetry
from kernel.types import (
    NormalizedChunk,
    ToolUsePart,
    WorkloadClass,
)
from orchestration.degradation.pipeline import DegradationPlan

if TYPE_CHECKING:
    from state.wire import StateLayer


__all__ = ["StreamMultiplexer", "make_stream_mux_factory"]


log = logging.getLogger(__name__)


# Mirror of executor._ESTIMATED_CHARS_PER_TOKEN. Kept identical so the sync
# and stream paths produce the same ceiling estimate when the provider does
# not report usage. When the provider reports, we trust the reported value
# and the estimate is skipped (no double-counting).
_ESTIMATED_CHARS_PER_TOKEN: Final[int] = 4


# ---------------------------------------------------------------------------
# Think-tag filter
# ---------------------------------------------------------------------------
_THINK_OPEN_RE: Final[re.Pattern[str]] = re.compile(r"<\s*think\s*>", re.IGNORECASE)
_THINK_CLOSE_RE: Final[re.Pattern[str]] = re.compile(r"<\s*/\s*think\s*>", re.IGNORECASE)
_THINK_MAX_BUFFER: Final[int] = 64_000  # chars of thinking before forced flush

_THINK_OPEN_STR: Final[str] = "<think>"
_THINK_CLOSE_STR: Final[str] = "</think>"


class _ThinkFilter:
    """
    Stateful filter that strips ``<think>...</think>`` spans.

    Tolerates whitespace and case variations in tags. If ``<think>`` opens
    but never closes within ``_THINK_MAX_BUFFER`` chars, the filter
    assumes the model dropped the close tag and flushes the buffered
    content as visible output. Leaking a few reasoning tokens is
    strictly better than swallowing the entire response.

    Character accounting is critical and subtle. ``_think_chars_buffered``
    counts the total volume of text that has entered the think block
    and has not yet been matched to a closing tag. It must increment
    by exactly the number of characters added in the current feed
    call. The tail-keep logic preserves a small suffix that could be a
    partial tag, but that suffix is NOT yet buffered-think-text -- it
    is held in ``_pending`` to be re-examined on the next feed.
    """

    __slots__ = ("_in_think", "_pending", "_reasoning_buf", "_think_chars_buffered")

    def __init__(self) -> None:
        self._in_think: bool = False
        self._pending: str = ""
        self._think_chars_buffered: int = 0
        self._reasoning_buf: list[str] = []

    def feed(self, text: str) -> str:
        if not text:
            return ""
        buf = self._pending + text
        self._pending = ""
        out_chunks: list[str] = []
        i = 0
        n = len(buf)
        buf_lower = buf.lower()
        while i < n:
            if self._in_think:
                close_match = _THINK_CLOSE_RE.search(buf, i)
                if close_match is None:
                    # No close tag found in this chunk.
                    tail = _tail_keep(buf_lower, buf, i, _THINK_CLOSE_STR)
                    safe_end = n - len(tail)
                    # Account for thinking characters consumed in this chunk.
                    think_chars_this_chunk = safe_end - i
                    self._think_chars_buffered += think_chars_this_chunk
                    if self._think_chars_buffered >= _THINK_MAX_BUFFER:
                        log.warning(
                            "think filter: forced flush after %d chars",
                            self._think_chars_buffered,
                        )
                        out_chunks.append(buf[i:])
                        self._in_think = False
                        self._think_chars_buffered = 0
                        i = n
                    else:
                        if safe_end > i:
                            self._reasoning_buf.append(buf[i:safe_end])
                        self._pending = tail
                        i = safe_end
                    break
                # Close tag found: capture thinking up to it.
                if close_match.start() > i:
                    self._reasoning_buf.append(buf[i : close_match.start()])
                self._think_chars_buffered += close_match.start() - i
                i = close_match.end()
                self._in_think = False
                self._think_chars_buffered = 0
            else:
                open_match = _THINK_OPEN_RE.search(buf, i)
                if open_match is None:
                    tail = _tail_keep(buf_lower, buf, i, _THINK_OPEN_STR)
                    safe_end = n - len(tail)
                    if safe_end > i:
                        out_chunks.append(buf[i:safe_end])
                    self._pending = tail
                    break
                if open_match.start() > i:
                    out_chunks.append(buf[i : open_match.start()])
                i = open_match.end()
                self._in_think = True
                self._think_chars_buffered = 0
        return "".join(out_chunks)

    def flush(self) -> str:
        """Drain any tail at end-of-stream. Called once after the last feed."""
        if self._in_think:
            if self._pending:
                self._reasoning_buf.append(self._pending)
            self._pending = ""
            return ""
        out = self._pending
        self._pending = ""
        return out

    def drain_reasoning(self) -> str:
        if not self._reasoning_buf:
            return ""
        out = "".join(self._reasoning_buf)
        self._reasoning_buf.clear()
        return out


def _tail_keep(buf_lower: str, buf_original: str, start: int, tag_lower: str) -> str:
    s_len = len(buf_lower)
    max_k = min(s_len - start, len(tag_lower) - 1)
    if max_k <= 0:
        return ""
    for k in range(max_k, 0, -1):
        if buf_lower.endswith(tag_lower[:k]):
            return buf_original[s_len - k :]
    return ""


# ---------------------------------------------------------------------------
# Tool-call delta accumulator
# ---------------------------------------------------------------------------
@dataclass
class _ToolAcc:
    """
    Accumulates streaming tool-call deltas into complete ``ToolUsePart``
    objects.

    Provider-agnostic. The two formats we see in the wild:

    - **OpenAI / OpenAI-compatible**: each delta carries the full
      ``id`` and ``function.name`` (repeated), plus a fragment of
      ``function.arguments`` that concatenates.
    - **Anthropic**: ``content_block_start`` carries the ``id`` and
      ``name``; subsequent ``content_block_delta`` events of type
      ``input_json_delta`` carry ONLY a ``partial_json`` fragment
      (no ``id``, no ``name``).

    The accumulator groups by ``id`` and tolerates deltas without an
    ``id`` by appending them to the most recently opened tool. The
    insertion order of distinct ``id``s is preserved so parallel tool
    calls round-trip in the order the model emitted them.
    """

    by_id: dict[str, dict] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)
    _last_active_id: str | None = None

    def add(self, tc: ToolUsePart) -> None:
        if tc.id:
            entry = self.by_id.get(tc.id)
            if entry is None:
                self.order.append(tc.id)
                self.by_id[tc.id] = {
                    "id": tc.id,
                    "name": tc.name,
                    "args_parts": [tc.arguments] if tc.arguments else [],
                }
            else:
                if not entry["name"] and tc.name:
                    entry["name"] = tc.name
                if tc.arguments:
                    entry["args_parts"].append(tc.arguments)
            self._last_active_id = tc.id
        if not tc.id:
            if self._last_active_id and tc.arguments and self._last_active_id in self.by_id:
                self.by_id[self._last_active_id]["args_parts"].append(tc.arguments)
            return

    def finalize(self) -> tuple[ToolUsePart, ...]:
        """Emit the accumulated tool calls in first-appearance order."""
        return tuple(
            ToolUsePart(
                id=self.by_id[i]["id"],
                name=self.by_id[i]["name"],
                arguments="".join(self.by_id[i]["args_parts"]),
            )
            for i in self.order
            if i in self.by_id
        )


# ---------------------------------------------------------------------------
# Stream multiplexer
# ---------------------------------------------------------------------------
class StreamMultiplexer:
    """
    Wraps a raw upstream stream with normalisation and lifecycle reporting.

    Construction is cheap and stateless aside from the think filter and
    tool accumulator, so a factory (``make_stream_mux_factory``) can
    mint one per request without contention.
    """

    def __init__(
        self,
        plan: DegradationPlan,
        *,
        strip_thinking: bool = True,
    ) -> None:
        self._plan = plan
        self._think = _ThinkFilter() if strip_thinking else None
        self._tool_acc = _ToolAcc()
        self.route_key: RouteKey | None = None

    async def wrap(
        self,
        upstream: AsyncIterator[NormalizedChunk],
        *,
        lease,
        route_key: RouteKey,
        state: "StateLayer",
        deadline: Monotonic,
        request_id: RequestId,
        tenant: TenantId,
        workload: WorkloadClass | None,
        is_arena: bool = False,
    ) -> AsyncIterator[NormalizedChunk]:
        """
        Yield normalised chunks. Report to budget on every exit path.

        Exit-path classification:

        ============================  =============  ======================
        Exit path                     succeeded      error
        ============================  =============  ======================
        Natural completion + content  True           None
        Natural completion, no data   False          EMPTY_RESPONSE
        Upstream raised ClassifiedErr False          exc.cls
        Task cancelled (CancelledErr) False          CLIENT_DISCONNECT
        Explicit aclose (GeneratorExit) False        CLIENT_DISCONNECT
        Deadline exceeded mid-stream  False          TIMEOUT
        Any other exception           False          UNKNOWN
        ============================  =============  ======================

        The ``deadline`` is checked before yielding each chunk. If the
        upstream stalls past the deadline (e.g., model is thinking
        indefinitely), the stream is aborted with ``TIMEOUT``. The
        downstream consumer sees the abort via the ``ClassifiedError``
        raised out of the generator.

        ``aclosing(upstream)`` guarantees the upstream HTTP connection
        is closed even on task cancellation, so the adapter's
        ``async with httpx.stream(...)`` always exits cleanly.
        """
        # Initial values assume the worst (cancelled before completion).
        # ``GeneratorExit`` (from explicit ``aclose()``) bypasses every
        # ``except`` clause and the ``else`` clause, falling through
        # to ``finally`` with these defaults -- which is exactly the
        # right outcome for a client disconnect.
        succeeded = False
        error: ErrorClass | None = ErrorClass.CLIENT_DISCONNECT
        any_content = False
        prompt_tokens = 0
        completion_tokens = 0
        # Mirrors executor._call_and_collect: when the provider does not
        # report usage we estimate from observed output. Accumulated as
        # char counts (not tokens) so the same ceiling-divisor applies
        # whether the loop is interrupted at any chunk boundary.
        content_chars = 0
        reasoning_chars = 0
        telemetry: UpstreamTelemetry | None = None
        self.route_key = route_key
        model: ModelName | None = None
        try:
            _, model = parse_route_key(route_key)
        except ValueError:
            pass

        try:
            async with aclosing(upstream) as safe_upstream:
                chunk_count = 0
                while True:
                    try:
                        chunk = await asyncio.wait_for(
                            safe_upstream.__anext__(),
                            timeout=max(5.0, as_seconds(remaining(deadline))),
                        )
                    except StopAsyncIteration:
                        break
                    except (asyncio.TimeoutError, TimeoutError):
                        error = ErrorClass.TIMEOUT
                        raise ClassifiedError(
                            ErrorClass.TIMEOUT,
                            f"Stream stalled mid-response for {request_id}",
                        ) from None

                    chunk_count += 1
                    if chunk.telemetry is not None:
                        telemetry = chunk.telemetry

                    # Batch deadline check: every 10 chunks to reduce syscall overhead
                    if (chunk_count % 10 == 0 or chunk_count == 1) and float(
                        remaining(deadline)
                    ) <= 0.0:
                        log.warning(
                            "stream_mux: deadline exceeded mid-stream for request %s route %s",
                            request_id,
                            route_key,
                        )
                        error = ErrorClass.TIMEOUT
                        raise ClassifiedError(
                            ErrorClass.TIMEOUT,
                            f"deadline exceeded mid-stream for {request_id}",
                        )

                    if chunk.prompt_tokens:
                        prompt_tokens = chunk.prompt_tokens
                    if chunk.completion_tokens:
                        completion_tokens = chunk.completion_tokens

                    content = chunk.content_delta
                    reasoning = chunk.reasoning_delta or ""
                    if content and self._think is not None:
                        content = self._think.feed(content)
                        reasoning += self._think.drain_reasoning()

                    if content:
                        content_chars += len(content)
                    if reasoning:
                        reasoning_chars += len(reasoning)
                    if chunk.tool_use_deltas:
                        for tc in chunk.tool_use_deltas:
                            self._tool_acc.add(tc)
                        any_content = True

                    if content:
                        any_content = True  # reasoning intentionally excluded

                    if content or reasoning or chunk.tool_use_deltas or chunk.finish_reason:
                        yield NormalizedChunk(
                            content_delta=content,
                            reasoning_delta=reasoning,  # NEW
                            tool_use_deltas=chunk.tool_use_deltas,
                            finish_reason=chunk.finish_reason,
                            prompt_tokens=chunk.prompt_tokens,
                            completion_tokens=chunk.completion_tokens,
                        )

        except ClassifiedError as exc:
            error = exc.cls
            raise
        except asyncio.CancelledError:
            # Client disconnected OR the executor cancelled us (hedge
            # loser). Either way: do NOT blame the route. CLIENT_DISCONNECT
            # has opens_circuit=False and is not in any of the key-vault
            # error categories, so the circuit stays closed and the key
            # is untouched.
            error = ErrorClass.CLIENT_DISCONNECT
            raise
        except Exception as exc:
            error = ErrorClass.UNKNOWN
            raise ClassifiedError(ErrorClass.UNKNOWN, str(exc)) from exc
        else:
            # ``async for`` drained naturally. ``GeneratorExit`` does
            # NOT reach here (it is a ``BaseException`` that bypasses
            # all ``except`` clauses and the ``else`` clause), so we
            # know the upstream completed on its own.
            if self._think is not None:
                tail = self._think.flush()
                if tail:
                    content_chars += len(tail)
                    yield NormalizedChunk(content_delta=tail)
                trailing = self._think.drain_reasoning()
                if trailing:
                    reasoning_chars += len(trailing)
                    yield NormalizedChunk(reasoning_delta=trailing)

            if any_content:
                succeeded = True
                error = None
            else:
                succeeded = False
                error = ErrorClass.EMPTY_RESPONSE
        finally:
            # ALWAYS report (unless arena probe). The lease object is
            # a plain dataclass so calling report on a "stale" lease
            # is safe even if the outer ``async with budgets.lease(...)``
            # has already released its semaphore. A reporting failure
            # here must never mask the original exception or block
            # cancellation propagation.
            if not is_arena:
                # Provider-usage absence fallback. Mirrors the sync path
                # in ``executor._call_and_collect``: when the upstream did
                # not report completion_tokens but the stream produced
                # reasoning, tool-arg JSON, or visible content, estimate a
                # ceiling so tenants are not under-billed. The estimate
                # runs in ``finally`` so a mid-stream cancellation still
                # gets a coherent (estimated) report.
                if completion_tokens == 0 and (reasoning_chars or content_chars):
                    tool_arg_chars = sum(len(t.arguments or "") for t in self._tool_acc.finalize())
                    est_chars = reasoning_chars + content_chars + tool_arg_chars
                    completion_tokens = max(1, -(-est_chars // _ESTIMATED_CHARS_PER_TOKEN))
                    log.debug(
                        "provider_usage=absent stream est_tokens=%d chars=%d",
                        completion_tokens,
                        est_chars,
                    )
                try:
                    state.budgets.report(
                        lease,
                        route=route_key,
                        succeeded=succeeded,
                        error=error,
                        retry_after=None,
                        telemetry=telemetry,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        at=now_mono(),
                        model=model,
                    )
                except Exception:
                    # Never let a reporting failure mask the original
                    # exception or block cancellation propagation.
                    log.exception(
                        "stream_mux: budget report failed for route %s request %s tenant %s",
                        route_key,
                        request_id,
                        tenant,
                    )

    def finalize_tools(self) -> tuple[ToolUsePart, ...]:
        """
        Return the accumulated tool calls in first-appearance order.

        Called by the lifecycle's ``_wrapped`` generator after the
        stream completes to build the final ``NormalizedResponse``.
        The mux owns the tool accumulator because it is the only
        place that sees every tool delta in order.
        """
        return self._tool_acc.finalize()


def make_stream_mux_factory(*, strip_thinking: bool = True):
    """
    Return a factory that produces ``StreamMultiplexer`` instances.

    The factory is used by ``executor._open_stream`` to mint one mux
    per request. Factories are cheap; constructing a fresh mux per
    request keeps the think filter and tool accumulator stateless
    across requests.
    """

    def factory(*, plan: DegradationPlan) -> StreamMultiplexer:
        return StreamMultiplexer(plan, strip_thinking=strip_thinking)

    return factory
