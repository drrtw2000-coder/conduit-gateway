"""Anthropic Messages API adapter."""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Any, AsyncIterator, Final

import httpx

from effects.adapters._errors import (
    classify_status_only,
    extract_body_excerpt,
    extract_error_fields,
    make_classified,
    parse_retry_after,
    parse_telemetry,
)
from effects.adapters.protocol import (
    CacheDirectives,
    Credentials,
    ProviderRequest,
)
from kernel.clock import as_seconds, remaining
from kernel.errors import ClassifiedError, ErrorClass
from kernel.identity import ModelName
from kernel.telemetry import TelemetryProfile, UpstreamTelemetry
from kernel.types import (
    CanonicalRequest,
    Capability,
    ImagePart,
    Message,
    NormalizedChunk,
    Route,
    TextPart,
    ToolChoiceNamed,
    ToolChoiceNone,
    ToolChoiceRequired,
    ToolResultPart,
    ToolUsePart,
)
from orchestration.tokenize.anthropic_tokenizer import AnthropicTokenizer
from state.rates import InMemoryRateLimiter

__all__ = ["AnthropicAdapter"]

_BASE_URL: Final[str] = "https://api.anthropic.com/v1"
_API_VERSION: Final[str] = "2023-06-01"
_PROMPT_CACHE_BETA: Final[str] = "prompt-caching-2024-07-31"


class AnthropicAdapter:
    name = "anthropic"

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        rate_limiter: InMemoryRateLimiter | None = None,
    ) -> None:
        self._http = http_client
        self._rate_limiter = rate_limiter
        self._tokenizer = AnthropicTokenizer()

    async def call(
        self,
        request: ProviderRequest,
        credentials: Credentials,
    ) -> AsyncIterator[NormalizedChunk]:
        if not credentials.api_key:
            raise ClassifiedError(ErrorClass.AUTH_INVALID, "no Anthropic API key")

        body = self._build_body(request)
        headers = self._build_headers(credentials.api_key, request)
        timeout = httpx.Timeout(
            max(1.0, as_seconds(remaining(request.deadline))),
            connect=10.0,
        )

        try:
            if request.stream:
                async for chunk in self._stream(
                    headers, body, timeout, request, credentials.key_index
                ):
                    yield chunk
            else:
                yield await self._sync(headers, body, timeout, request, credentials.key_index)
        except ClassifiedError:
            raise
        except httpx.TimeoutException as exc:
            raise ClassifiedError(ErrorClass.TIMEOUT, str(exc)) from exc
        except httpx.ConnectError as exc:
            raise ClassifiedError(ErrorClass.CONNECTION, str(exc)) from exc
        except httpx.HTTPStatusError as exc:
            raise self._classify_http(exc) from exc
        except Exception as exc:
            raise ClassifiedError(ErrorClass.UNKNOWN, str(exc)) from exc

    def count_tokens(self, request: CanonicalRequest, route: Route) -> int:
        return self._tokenizer.count(request, route.model)

    def classify_error(self, exc: BaseException) -> ClassifiedError:
        if isinstance(exc, ClassifiedError):
            return exc
        if isinstance(exc, httpx.HTTPStatusError):
            return self._classify_http(exc)
        if isinstance(exc, httpx.TimeoutException):
            return ClassifiedError(ErrorClass.TIMEOUT, str(exc))
        if isinstance(exc, httpx.ConnectError):
            return ClassifiedError(ErrorClass.CONNECTION, str(exc))
        return ClassifiedError(ErrorClass.UNKNOWN, str(exc))

    def _telemetry_from(
        self,
        response: httpx.Response,
        request: ProviderRequest | None = None,
    ) -> UpstreamTelemetry:
        profile = request.telemetry_profile if request is not None else TelemetryProfile.NONE
        return parse_telemetry(
            response.headers,
            profile,
            response.status_code,
        )

    def capabilities_for(self, model: ModelName) -> Capability:
        low = str(model).lower()
        caps = (
            Capability.CHAT
            | Capability.STREAMING
            | Capability.SYSTEM_PROMPT
            | Capability.STOP_SEQUENCES
            | Capability.TOOLS
            | Capability.TOOLS_PARALLEL
            | Capability.VISION
            | Capability.PROMPT_CACHE
        )
        if "haiku" in low or "sonnet" in low or "opus" in low:
            caps |= Capability.LONG_CONTEXT
        return caps

    def cache_directives(self, request: ProviderRequest) -> CacheDirectives | None:
        canonical = request.canonical
        if canonical.system.is_empty and not canonical.tools:
            return None
        hasher = hashlib.blake2b(digest_size=16)
        hasher.update(canonical.system.text_only().encode())
        for tool in canonical.tools:
            hasher.update(tool.name.encode())
            hasher.update(tool.parameters_json.encode())
        breakpoint_count = 1 + (1 if canonical.tools else 0)
        return CacheDirectives(
            cacheable_prefix_hash=hasher.digest(),
            breakpoint_count=breakpoint_count,
        )

    def _build_headers(self, api_key: str, request: ProviderRequest) -> dict[str, str]:
        headers = {
            "x-api-key": api_key,
            "anthropic-version": _API_VERSION,
            "content-type": "application/json",
        }
        if (request.route.capabilities & Capability.PROMPT_CACHE) == Capability.PROMPT_CACHE:
            headers["anthropic-beta"] = _PROMPT_CACHE_BETA
        return headers

    def _build_body(self, request: ProviderRequest) -> dict[str, Any]:
        canonical = request.canonical
        route = request.route
        sampling = canonical.sampling

        body: dict[str, Any] = {
            "model": str(route.model),
            "messages": self._build_messages(canonical),
            "max_tokens": min(
                sampling.max_tokens, route.max_output_tokens or max(256, route.honest_context // 2)
            ),
            "stream": request.stream,
        }

        body["temperature"] = sampling.temperature
        if sampling.top_p is not None and sampling.temperature == 1.0:
            body.pop("temperature")
            body["top_p"] = sampling.top_p

        if sampling.stop:
            body["stop_sequences"] = list(sampling.stop)

        if not canonical.system.is_empty:
            body["system"] = self._build_system_blocks(canonical, request.route)

        if canonical.tools:
            body["tools"] = self._build_tools(canonical, request.route)
            tool_choice = canonical.tool_choice
            if isinstance(tool_choice, ToolChoiceRequired):
                body["tool_choice"] = {"type": "any"}
            elif isinstance(tool_choice, ToolChoiceNone):
                body.pop("tools", None)
            elif isinstance(tool_choice, ToolChoiceNamed):
                body["tool_choice"] = {"type": "tool", "name": tool_choice.name}

        return body

    def _build_system_blocks(
        self,
        canonical: CanonicalRequest,
        route: Route,
    ) -> list[dict[str, Any]]:
        text = canonical.system.text_only()
        if not text:
            return []
        block: dict[str, Any] = {"type": "text", "text": text}
        if (route.capabilities & Capability.PROMPT_CACHE) == Capability.PROMPT_CACHE:
            block["cache_control"] = {"type": "ephemeral"}
        return [block]

    def _build_tools(self, canonical: CanonicalRequest, route: Route) -> list[dict[str, Any]]:
        tools_out: list[dict[str, Any]] = []
        last_idx = len(canonical.tools) - 1
        cache_capable = (route.capabilities & Capability.PROMPT_CACHE) == Capability.PROMPT_CACHE
        for index, tool in enumerate(canonical.tools):
            entry: dict[str, Any] = {
                "name": tool.name,
                "description": tool.description,
                "input_schema": json.loads(tool.parameters_json),
            }
            if cache_capable and index == last_idx:
                entry["cache_control"] = {"type": "ephemeral"}
            tools_out.append(entry)
        return tools_out

    def _build_messages(self, canonical: CanonicalRequest) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for message in canonical.messages:
            out.extend(self._lower_message(message))
        return out

    def _lower_message(self, message: Message) -> list[dict[str, Any]]:
        if message.role == "tool":
            results = [part for part in message.content.parts if isinstance(part, ToolResultPart)]
            if not results:
                return []
            blocks = [
                {
                    "type": "tool_result",
                    "tool_use_id": result.tool_use_id,
                    "content": result.text,
                    **({"is_error": True} if result.is_error else {}),
                }
                for result in results
            ]
            return [{"role": "user", "content": blocks}]

        blocks: list[dict[str, Any]] = []
        has_tool_use = False
        for part in message.content.parts:
            if isinstance(part, TextPart) and part.text:
                blocks.append({"type": "text", "text": part.text})
            elif isinstance(part, ImagePart):
                blocks.append(self._lower_image(part))
            elif isinstance(part, ToolUsePart):
                has_tool_use = True
                try:
                    args = json.loads(part.arguments) if part.arguments else {}
                except json.JSONDecodeError:
                    args = {"_raw": part.arguments}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": part.id,
                        "name": part.name,
                        "input": args,
                    }
                )

        if not blocks:
            return []

        role = "assistant" if has_tool_use else message.role
        return [{"role": role, "content": blocks}]

    def _lower_image(self, part: ImagePart) -> dict[str, Any]:
        if isinstance(part.data, str):
            return {
                "type": "image",
                "source": {"type": "url", "url": part.data},
            }
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": part.mime,
                "data": base64.b64encode(part.data).decode("ascii"),
            },
        }

    async def _sync(
        self,
        headers: dict[str, str],
        body: dict[str, Any],
        timeout: httpx.Timeout,
        request: ProviderRequest,
        key_index: int | None = None,
    ) -> NormalizedChunk:
        url = f"{_BASE_URL}/messages"
        resp = await self._http.post(url, headers=headers, json=body, timeout=timeout)
        if self._rate_limiter is not None:
            self._rate_limiter.sync_headers(
                request.route.provider,
                resp.headers,
                resp.status_code,
                request.route.model,
                key_index,
            )
        if resp.status_code >= 400:
            try:
                resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise self._classify_http(exc, request) from exc
        telemetry = self._telemetry_from(resp, request)

        data = resp.json()
        content_text = ""
        tool_uses: list[ToolUsePart] = []
        for block in data.get("content", []) or []:
            block_type = block.get("type")
            if block_type == "text":
                content_text += block.get("text", "")
            elif block_type == "tool_use":
                inp = block.get("input")
                if isinstance(inp, (dict, list)):
                    args = json.dumps(inp, ensure_ascii=False)
                else:
                    args = "{}"
                tool_uses.append(
                    ToolUsePart(
                        id=block.get("id", ""),
                        name=block.get("name", ""),
                        arguments=args,
                    )
                )

        usage = data.get("usage", {}) or {}
        prompt_tokens = (
            (usage.get("input_tokens") or 0)
            + (usage.get("cache_creation_input_tokens") or 0)
            + (usage.get("cache_read_input_tokens") or 0)
        )
        completion_tokens = usage.get("output_tokens", 0)

        return NormalizedChunk(
            content_delta=content_text,
            tool_use_deltas=tuple(tool_uses),
            finish_reason=_map_stop_reason(data.get("stop_reason", "end_turn")),
            prompt_tokens=prompt_tokens or None,
            completion_tokens=completion_tokens or None,
            telemetry=telemetry,
        )

    async def _stream(
        self,
        headers: dict[str, str],
        body: dict[str, Any],
        timeout: httpx.Timeout,
        request: ProviderRequest,
        key_index: int | None = None,
    ) -> AsyncIterator[NormalizedChunk]:
        url = f"{_BASE_URL}/messages"
        tool_block_state: dict[int, dict[str, str]] = {}

        async with self._http.stream(
            "POST",
            url,
            headers=headers,
            json=body,
            timeout=timeout,
        ) as resp:
            if self._rate_limiter is not None:
                self._rate_limiter.sync_headers(
                    request.route.provider,
                    resp.headers,
                    resp.status_code,
                    request.route.model,
                    key_index,
                )
            if resp.status_code >= 400:
                await resp.aread()
                try:
                    resp.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    raise self._classify_http(exc, request) from exc
            telemetry = self._telemetry_from(resp, request)

            event_name: str | None = None
            async for line in resp.aiter_lines():
                if not line:
                    event_name = None
                    continue
                if line.startswith("event: "):
                    event_name = line[7:].strip()
                    continue
                if not line.startswith("data: "):
                    continue
                payload = line[6:].strip()
                if not payload:
                    continue
                try:
                    data = json.loads(payload)
                except json.JSONDecodeError:
                    continue

                if event_name == "message_start":
                    usage = data.get("message", {}).get("usage", {}) or {}
                    input_tokens = usage.get("input_tokens", 0)
                    cache_creation = usage.get("cache_creation_input_tokens", 0)
                    cache_read = usage.get("cache_read_input_tokens", 0)

                    # ARCHITECTURAL FIX: Sum all prompt token types
                    total_prompt = input_tokens + cache_creation + cache_read

                    if total_prompt > 0:
                        yield NormalizedChunk(
                            prompt_tokens=total_prompt,
                            telemetry=telemetry,
                        )

                elif event_name == "content_block_start":
                    index = data.get("index", 0)
                    block = data.get("content_block", {}) or {}
                    if block.get("type") == "tool_use":
                        tool_block_state[index] = {
                            "id": block.get("id", ""),
                            "name": block.get("name", ""),
                            "args_buf": "",
                        }
                        yield NormalizedChunk(
                            tool_use_deltas=(
                                ToolUsePart(
                                    id=block.get("id", ""),
                                    name=block.get("name", ""),
                                    arguments="",
                                ),
                            ),
                            telemetry=telemetry,
                        )

                elif event_name == "content_block_delta":
                    index = data.get("index", 0)
                    delta = data.get("delta", {}) or {}
                    if delta.get("type") == "text_delta":
                        text = delta.get("text", "")
                        if text:
                            yield NormalizedChunk(content_delta=text, telemetry=telemetry)
                    elif delta.get("type") == "input_json_delta":
                        partial = delta.get("partial_json", "")
                        state = tool_block_state.get(index)
                        if state is not None and partial:
                            state["args_buf"] += partial
                            yield NormalizedChunk(
                                tool_use_deltas=(
                                    ToolUsePart(
                                        id=state["id"],
                                        name="",
                                        arguments=partial,
                                    ),
                                ),
                                telemetry=telemetry,
                            )

                elif event_name == "message_delta":
                    delta = data.get("delta", {}) or {}
                    usage = data.get("usage", {}) or {}
                    stop_reason = delta.get("stop_reason")
                    if stop_reason:
                        yield NormalizedChunk(
                            finish_reason=_map_stop_reason(stop_reason),
                            completion_tokens=usage.get("output_tokens"),
                            telemetry=telemetry,
                        )
                    elif usage.get("output_tokens"):
                        yield NormalizedChunk(
                            completion_tokens=usage["output_tokens"],
                            telemetry=telemetry,
                        )

                elif event_name == "message_stop":
                    return

                elif event_name == "error":
                    err = data.get("error", {}) or {}
                    err_type = (err.get("type") or "").lower()
                    err_msg = err.get("message", "")
                    cls = ErrorClass.UNKNOWN
                    if "overload" in err_type:
                        cls = ErrorClass.UPSTREAM_5XX
                    elif "rate_limit" in err_type:
                        cls = ErrorClass.RATE_LIMITED
                    raise ClassifiedError(cls, err_msg)

    def _classify_http(
        self,
        exc: httpx.HTTPStatusError,
        request: ProviderRequest | None = None,
    ) -> ClassifiedError:
        response = exc.response
        status = response.status_code
        body = extract_body_excerpt(response)
        fields = extract_error_fields(body)
        retry_after = parse_retry_after(response.headers)
        telemetry = self._telemetry_from(response, request)
        combined = f"{body} {fields.type} {fields.message}".lower()

        if status == 401 or "authentication" in combined:
            cls = ErrorClass.AUTH_INVALID
        elif status == 403:
            if "billing" in combined or "credit" in combined or "payment" in combined:
                cls = ErrorClass.PAYMENT_REQUIRED
            else:
                cls = ErrorClass.PROVIDER_BLOCKED
        elif status == 404 or "not_found" in combined:
            cls = ErrorClass.MODEL_GONE
        elif status == 429 or "rate_limit" in combined:
            cls = ErrorClass.RATE_LIMITED
        elif "overloaded" in combined:
            cls = ErrorClass.UPSTREAM_5XX
        elif status == 413 or "prompt_too_long" in combined or "too_long" in combined:
            cls = ErrorClass.CONTEXT_OVERFLOW
        elif "content" in combined and (
            "policy" in combined or "filter" in combined or "safety" in combined
        ):
            cls = ErrorClass.CONTENT_FILTERED
        elif status == 400:
            if "tool" in combined and "not" in combined:
                cls = ErrorClass.TOOL_UNSUPPORTED
            elif "context" in combined or "too long" in combined:
                cls = ErrorClass.CONTEXT_OVERFLOW
            else:
                cls = ErrorClass.BAD_REQUEST
        elif 500 <= status < 600:
            cls = ErrorClass.UPSTREAM_5XX
        elif "content" in combined and (
            "policy" in combined or "filter" in combined or "safety" in combined
        ):
            cls = ErrorClass.CONTENT_FILTERED
        else:
            cls = classify_status_only(status)

        return make_classified(cls, body, fields.message, retry_after, telemetry)


def _map_stop_reason(reason: str) -> str:
    return {
        "end_turn": "stop",
        "max_tokens": "length",
        "stop_sequence": "stop",
        "tool_use": "tool_calls",
    }.get(reason, "stop")
