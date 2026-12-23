"""OpenAI-compatible adapter."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import Any, AsyncIterator, Final

import httpx

from effects.adapters._errors import (
    ErrorFields,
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
from kernel.clock import Monotonic, as_seconds, remaining
from kernel.errors import ClassifiedError, ErrorClass
from kernel.identity import ModelName
from kernel.telemetry import TelemetryProfile, UpstreamTelemetry
from kernel.types import (
    CanonicalRequest,
    Capability,
    ImagePart,
    Message,
    NormalizedChunk,
    ResponseFormatJsonObject,
    ResponseFormatJsonSchema,
    Route,
    SamplingParams,
    TextPart,
    Tool,
    ToolChoiceAuto,
    ToolChoiceNamed,
    ToolChoiceNone,
    ToolChoiceRequired,
    ToolResultPart,
    ToolUsePart,
)
from orchestration.tokenize.openai_tokenizer import OpenAITokenizer
from state.rates import InMemoryRateLimiter

__all__ = ["OpenAICompatAdapter", "OpenAICompatConfig"]


@dataclass(frozen=True, slots=True)
class OpenAICompatConfig:
    """Per-provider base URL plus provider-specific quirks."""

    base_url: str
    quirks: frozenset[str] = frozenset()


_DEFAULT_TIMEOUT: Final[float] = 60.0


class OpenAICompatAdapter:
    name = "openai_compat"

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        providers: dict[str, OpenAICompatConfig],
        rate_limiter: InMemoryRateLimiter | None = None,
    ) -> None:
        self._http = http_client
        self._providers = providers
        self._rate_limiter = rate_limiter
        self._tokenizer = OpenAITokenizer()

    async def call(
        self,
        request: ProviderRequest,
        credentials: Credentials,
    ) -> AsyncIterator[NormalizedChunk]:
        provider = str(request.route.provider)
        cfg = self._providers.get(provider)
        if cfg is None:
            raise ClassifiedError(ErrorClass.UNKNOWN, f"no base_url for provider {provider}")
        if not credentials.api_key:
            raise ClassifiedError(ErrorClass.AUTH_INVALID, f"no API key for {provider}")

        body = self._build_body(request, cfg)
        headers = {
            "Authorization": f"Bearer {credentials.api_key}",
            "Content-Type": "application/json",
        }
        timeout = self._timeout_for(request.deadline)

        try:
            if request.stream:
                async for chunk in self._stream(
                    cfg.base_url, headers, body, timeout, request, credentials.key_index
                ):
                    yield chunk
            else:
                yield await self._sync(
                    cfg.base_url, headers, body, timeout, request, credentials.key_index
                )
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
        del model
        return Capability.NONE

    def cache_directives(self, request: ProviderRequest) -> CacheDirectives | None:
        del request
        return None

    def _timeout_for(self, deadline: Monotonic) -> httpx.Timeout:
        secs = max(1.0, as_seconds(remaining(deadline)))
        return httpx.Timeout(secs, connect=min(10.0, secs))

    def _build_body(self, request: ProviderRequest, cfg: OpenAICompatConfig) -> dict[str, Any]:
        canonical = request.canonical
        route = request.route

        body: dict[str, Any] = {
            "model": str(route.model),
            "messages": self._build_messages(canonical),
            "max_tokens": self._compute_max_tokens(canonical.sampling, route, cfg),
            "temperature": canonical.sampling.temperature,
            "stream": request.stream,
        }
        if canonical.sampling.top_p is not None:
            body["top_p"] = canonical.sampling.top_p
        if canonical.sampling.stop:
            body["stop"] = list(canonical.sampling.stop)
        if canonical.sampling.seed is not None and "no_seed" not in cfg.quirks:
            body["seed"] = canonical.sampling.seed
        if canonical.sampling.n > 1:
            raise ClassifiedError(
                ErrorClass.BAD_REQUEST,
                "n > 1 is not supported; the gateway processes a single choice per request",
            )

        # Groq hybrid reasoning (Qwen 3.6 / GPT-OSS / Qwen3).
        # Only forward reasoning params to providers that opt in via quirk.
        if "reasoning" in cfg.quirks:
            if canonical.sampling.reasoning_effort is not None:
                body["reasoning_effort"] = canonical.sampling.reasoning_effort
            if canonical.sampling.reasoning_format is not None:
                body["reasoning_format"] = canonical.sampling.reasoning_format
            if canonical.sampling.include_reasoning is not None:
                body["include_reasoning"] = canonical.sampling.include_reasoning

        if request.stream and "no_stream_options" not in cfg.quirks:
            body["stream_options"] = {"include_usage": True}

        if canonical.tools:
            from effects.adapters._tool_args import soften_parameters_schema

            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        # Soften integer/number/boolean so providers that
                        # validate tool-call args accept stringified scalars
                        # from weaker models; we re-coerce on the way out.
                        "parameters": soften_parameters_schema(json.loads(tool.parameters_json)),
                    },
                }
                for tool in canonical.tools
            ]
            body["tool_choice"] = self._lower_tool_choice(canonical.tool_choice, cfg)

        response_format = canonical.response_format
        if isinstance(response_format, ResponseFormatJsonObject):
            body["response_format"] = {"type": "json_object"}
        elif isinstance(response_format, ResponseFormatJsonSchema):
            if "json_object_only" in cfg.quirks:
                body["response_format"] = {"type": "json_object"}
            else:
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": response_format.name,
                        "schema": json.loads(response_format.schema_json),
                        "strict": response_format.strict,
                    },
                }

        return body

    def _compute_max_tokens(
        self,
        sampling: SamplingParams,
        route: Route,
        cfg: OpenAICompatConfig,
    ) -> int:
        if "no_max_tokens_split" in cfg.quirks:
            return sampling.max_tokens
        return min(
            sampling.max_tokens, route.max_output_tokens or max(64, route.honest_context // 2)
        )

    def _build_messages(self, canonical: CanonicalRequest) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        if not canonical.system.is_empty:
            messages.append({"role": "system", "content": canonical.system.text_only()})
        for message in canonical.messages:
            messages.append(self._lower_message(message))
        return messages

    def _lower_message(self, message: Message) -> dict[str, Any]:
        if message.role == "tool":
            results = [part for part in message.content.parts if isinstance(part, ToolResultPart)]
            if results:
                result = results[0]
                return {
                    "role": "tool",
                    "tool_call_id": result.tool_use_id,
                    "content": result.text,
                }

        text_parts: list[str] = []
        image_parts: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []

        for part in message.content.parts:
            if isinstance(part, TextPart):
                text_parts.append(part.text)
            elif isinstance(part, ImagePart):
                image_parts.append(self._lower_image(part))
            elif isinstance(part, ToolUsePart):
                tool_calls.append(self._lower_tool_call(part))

        entry: dict[str, Any]
        if image_parts:
            content_blocks: list[dict[str, Any]] = []
            if text_parts:
                content_blocks.append({"type": "text", "text": "\n".join(text_parts)})
            content_blocks.extend(image_parts)
            entry = {"role": message.role, "content": content_blocks}
        else:
            text = "\n".join(text_parts) if text_parts else ""
            entry = {"role": message.role, "content": text or None}

        if tool_calls:
            entry["tool_calls"] = tool_calls
        return entry

    def _lower_image(self, part: ImagePart) -> dict[str, Any]:
        if isinstance(part.data, str):
            url = part.data
        else:
            b64 = base64.b64encode(part.data).decode("ascii")
            url = f"data:{part.mime};base64,{b64}"
        return {
            "type": "image_url",
            "image_url": {"url": url, "detail": part.detail},
        }

    def _lower_tool_call(self, part: ToolUsePart) -> dict[str, Any]:
        return {
            "id": part.id,
            "type": "function",
            "function": {"name": part.name, "arguments": part.arguments},
        }

    def _lower_tool_choice(
        self,
        tool_choice: object,
        cfg: OpenAICompatConfig,
    ) -> str | dict[str, Any]:
        if isinstance(tool_choice, ToolChoiceAuto):
            return "auto"
        if isinstance(tool_choice, ToolChoiceNone):
            return "none"
        if isinstance(tool_choice, ToolChoiceRequired):
            return "required"
        if isinstance(tool_choice, ToolChoiceNamed):
            if "tool_choice_string_only" in cfg.quirks:
                return "required"
            return {"type": "function", "function": {"name": tool_choice.name}}
        return "auto"

    async def _sync(
        self,
        base_url: str,
        headers: dict[str, str],
        body: dict[str, Any],
        timeout: httpx.Timeout,
        request: ProviderRequest,
        key_index: int | None = None,
    ) -> NormalizedChunk:
        url = f"{base_url}/chat/completions"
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
        if not data.get("choices"):
            raise ClassifiedError(ErrorClass.EMPTY_RESPONSE, "no choices in response")

        choice = data["choices"][0]
        msg = choice.get("message", {}) or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        tool_uses = self._extract_tool_calls(
            msg.get("tool_calls") or [],
            tools=request.canonical.tools,
        )
        usage = data.get("usage", {}) or {}
        finish = choice.get("finish_reason") or "stop"

        return NormalizedChunk(
            content_delta=content,
            reasoning_delta=reasoning,  # NEW
            tool_use_deltas=tuple(tool_uses),
            finish_reason=finish,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            telemetry=telemetry,
        )

    async def _stream(
        self,
        base_url: str,
        headers: dict[str, str],
        body: dict[str, Any],
        timeout: httpx.Timeout,
        request: ProviderRequest,
        key_index: int | None = None,
    ) -> AsyncIterator[NormalizedChunk]:
        url = f"{base_url}/chat/completions"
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

            async for line in resp.aiter_lines():
                if not line or not line.startswith("data: "):
                    continue
                payload = line[6:].strip()
                if payload == "[DONE]":
                    return
                try:
                    data = json.loads(payload)
                except json.JSONDecodeError:
                    continue

                if not data.get("choices"):
                    if "usage" in data:
                        usage = data["usage"]
                        yield NormalizedChunk(
                            prompt_tokens=usage.get("prompt_tokens"),
                            completion_tokens=usage.get("completion_tokens"),
                            telemetry=telemetry,
                        )
                    continue

                choice = data["choices"][0]
                delta = choice.get("delta", {}) or {}
                content = delta.get("content") or ""
                reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                tool_uses = self._extract_tool_calls(
                    delta.get("tool_calls") or [],
                    tools=request.canonical.tools,
                    partial=True,
                )
                finish = choice.get("finish_reason")

                if content or reasoning or tool_uses or finish:
                    yield NormalizedChunk(
                        content_delta=content,
                        reasoning_delta=reasoning,  # NEW
                        tool_use_deltas=tuple(tool_uses),
                        finish_reason=finish,
                        telemetry=telemetry,
                    )

    def _extract_tool_calls(
        self,
        raw: list[dict[str, Any]],
        *,
        tools: tuple[Tool, ...] = (),
        partial: bool = False,
    ) -> list[ToolUsePart]:
        from effects.adapters._tool_args import coerce_tool_use, tools_by_name

        by_name = tools_by_name(tools) if tools else {}
        out: list[ToolUsePart] = []
        for tool_call in raw:
            fn = tool_call.get("function") or {}
            args = fn.get("arguments")
            if args is None:
                args = ""
            elif not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            part = ToolUsePart(
                id=tool_call.get("id") or "",
                name=fn.get("name") or "",
                arguments=args,
            )
            # Stream fragments are incomplete JSON — only coerce complete objects.
            if by_name and part.name and part.arguments:
                if not partial:
                    part = coerce_tool_use(part, by_name)
                else:
                    try:
                        json.loads(part.arguments)
                    except (json.JSONDecodeError, TypeError):
                        pass
                    else:
                        part = coerce_tool_use(part, by_name)
            out.append(part)
        return out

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
        combined = f"{body} {fields.code} {fields.type} {fields.message}".lower()

        cls = self._refine_class(status, combined, fields)
        return make_classified(cls, body, fields.message, retry_after, telemetry)

    def _refine_class(self, status: int, combined: str, fields: ErrorFields) -> ErrorClass:
        if status == 401 or "invalid_api_key" in combined or "unauthorized" in combined:
            return ErrorClass.AUTH_INVALID
        if status == 402 or ("insufficient" in combined and "rate" not in combined):
            return ErrorClass.PAYMENT_REQUIRED
        if status in (404, 410):
            return ErrorClass.MODEL_GONE
        if status == 403:
            if "billing" in combined or "balance" in combined or "credit" in combined:
                return ErrorClass.PAYMENT_REQUIRED
            return ErrorClass.PROVIDER_BLOCKED
        if status == 429:
            if "quota" in combined or "exhausted" in combined:
                return ErrorClass.AUTH_EXHAUSTED
            return ErrorClass.RATE_LIMITED
        if status == 413:
            return ErrorClass.CONTEXT_OVERFLOW
        if "content" in combined and (
            "filter" in combined or "policy" in combined or "safety" in combined
        ):
            return ErrorClass.CONTENT_FILTERED
        if status == 400:
            if "context" in combined or "too long" in combined or "maximum context" in combined:
                return ErrorClass.CONTEXT_OVERFLOW
            if (
                "not a valid model" in combined
                or "invalid model" in combined
                or "model_not_found" in combined
                or "model_unavailable" in combined
                or "no such model" in combined
                or "model not found" in combined
                or "unknown model" in combined
                or "does not support chat" in combined
            ):
                # The route's model does not exist on this provider (or
                # cannot serve chat at all). That is a catalog problem,
                # not a request-shape problem: classify as MODEL_GONE so
                # the circuit/quarantine machinery retires the route
                # instead of retrying it forever.
                return ErrorClass.MODEL_GONE
            if "tool" in combined and ("not supported" in combined or "unsupported" in combined):
                return ErrorClass.TOOL_UNSUPPORTED
            if "json" in combined and ("invalid" in combined or "schema" in combined):
                return ErrorClass.SCHEMA_INVALID
            return ErrorClass.BAD_REQUEST
        if 500 <= status < 600:
            return ErrorClass.UPSTREAM_5XX
        return classify_status_only(status)
