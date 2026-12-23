"""Google Gemini adapter."""

from __future__ import annotations

import base64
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
    ResponseFormatJsonObject,
    ResponseFormatJsonSchema,
    Route,
    TextPart,
    ToolChoiceNamed,
    ToolChoiceNone,
    ToolChoiceRequired,
    ToolResultPart,
    ToolUsePart,
)
from orchestration.tokenize.gemini_tokenizer import GeminiTokenizer
from state.rates import InMemoryRateLimiter

__all__ = ["GeminiAdapter"]

_BASE_URL: Final[str] = "https://generativelanguage.googleapis.com/v1beta"

_OPENAI_ONLY_SCHEMA_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "$schema",
        "additionalProperties",
        "definitions",
        "$defs",
        "$ref",
        "default",
        "examples",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "patternProperties",
        "uniqueItems",
    }
)


def _sanitize_schema(schema: Any) -> Any:
    if isinstance(schema, dict):
        return {
            key: _sanitize_schema(value)
            for key, value in schema.items()
            if key not in _OPENAI_ONLY_SCHEMA_FIELDS
        }
    if isinstance(schema, list):
        return [_sanitize_schema(item) for item in schema]
    return schema


class GeminiAdapter:
    name = "gemini"

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        rate_limiter: InMemoryRateLimiter | None = None,
    ) -> None:
        self._http = http_client
        self._rate_limiter = rate_limiter
        self._tokenizer = GeminiTokenizer()

    async def call(
        self,
        request: ProviderRequest,
        credentials: Credentials,
    ) -> AsyncIterator[NormalizedChunk]:
        if not credentials.api_key:
            raise ClassifiedError(ErrorClass.AUTH_INVALID, "no Gemini API key")

        body = self._build_body(request)
        timeout = httpx.Timeout(
            max(1.0, as_seconds(remaining(request.deadline))),
            connect=10.0,
        )

        try:
            if request.stream:
                async for chunk in self._stream(
                    str(request.route.model),
                    credentials.api_key,
                    body,
                    timeout,
                    request,
                    credentials.key_index,
                ):
                    yield chunk
            else:
                yield await self._sync(
                    str(request.route.model),
                    credentials.api_key,
                    body,
                    timeout,
                    request,
                    credentials.key_index,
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
        low = str(model).lower()
        caps = (
            Capability.CHAT
            | Capability.STREAMING
            | Capability.SYSTEM_PROMPT
            | Capability.JSON_MODE
            | Capability.JSON_SCHEMA
            | Capability.TOOLS
            | Capability.VISION
            | Capability.STOP_SEQUENCES
        )
        if "1.5" in low or "2.0" in low or "2.5" in low:
            caps |= Capability.LONG_CONTEXT
        return caps

    def cache_directives(self, request: ProviderRequest) -> CacheDirectives | None:
        del request
        return None

    def _build_body(self, request: ProviderRequest) -> dict[str, Any]:
        canonical = request.canonical
        route = request.route
        sampling = canonical.sampling

        contents = self._build_contents(canonical)
        gen_config: dict[str, Any] = {
            "maxOutputTokens": min(
                sampling.max_tokens, route.max_output_tokens or max(256, route.honest_context // 2)
            ),
            "temperature": sampling.temperature,
        }
        if sampling.top_p is not None:
            gen_config["topP"] = sampling.top_p
        if sampling.top_k is not None:
            gen_config["topK"] = sampling.top_k
        if sampling.stop:
            gen_config["stopSequences"] = list(sampling.stop)

        body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_config,
        }

        if not canonical.system.is_empty:
            body["systemInstruction"] = {"parts": [{"text": canonical.system.text_only()}]}

        if canonical.tools:
            body["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": tool.name,
                            "description": tool.description,
                            "parameters": _sanitize_schema(json.loads(tool.parameters_json)),
                        }
                        for tool in canonical.tools
                    ],
                }
            ]
            body["toolConfig"] = {
                "functionCallingConfig": {"mode": self._lower_tool_choice(canonical.tool_choice)}
            }

        response_format = canonical.response_format
        if isinstance(response_format, ResponseFormatJsonObject):
            gen_config["responseMimeType"] = "application/json"
        elif isinstance(response_format, ResponseFormatJsonSchema):
            gen_config["responseMimeType"] = "application/json"
            gen_config["responseSchema"] = _sanitize_schema(json.loads(response_format.schema_json))

        body["safetySettings"] = [
            {"category": category, "threshold": "BLOCK_NONE"}
            for category in (
                "HARM_CATEGORY_HARASSMENT",
                "HARM_CATEGORY_HATE_SPEECH",
                "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                "HARM_CATEGORY_DANGEROUS_CONTENT",
            )
        ]

        return body

    def _build_contents(self, canonical: CanonicalRequest) -> list[dict[str, Any]]:
        name_by_id: dict[str, str] = {}
        for message in canonical.messages:
            for part in message.content.parts:
                if isinstance(part, ToolUsePart) and part.id:
                    name_by_id[part.id] = part.name

        out: list[dict[str, Any]] = []
        for message in canonical.messages:
            entry = self._lower_message(message, name_by_id)
            if entry:
                out.append(entry)
        return out

    def _lower_message(
        self, message: Message, name_by_id: dict[str, str] | None = None
    ) -> dict[str, Any] | None:
        name_by_id = name_by_id or {}
        role = "user" if message.role in ("user", "tool") else "model"
        parts: list[dict[str, Any]] = []

        if message.role == "tool":
            for part in message.content.parts:
                if isinstance(part, ToolResultPart):
                    try:
                        response_obj = json.loads(part.text)
                    except json.JSONDecodeError:
                        response_obj = {"output": part.text}
                    fn_name = name_by_id.get(part.tool_use_id, "")
                    if not fn_name and part.tool_use_id.startswith("call_"):
                        fn_name = part.tool_use_id[len("call_") :]  # recover our synthetic id
                    parts.append({"functionResponse": {"name": fn_name, "response": response_obj}})
        else:
            for part in message.content.parts:
                if isinstance(part, TextPart) and part.text:
                    parts.append({"text": part.text})
                elif isinstance(part, ImagePart):
                    parts.append(self._lower_image(part))
                elif isinstance(part, ToolUsePart):
                    try:
                        args = json.loads(part.arguments) if part.arguments else {}
                    except json.JSONDecodeError:
                        args = {"_raw": part.arguments}
                    parts.append({"functionCall": {"name": part.name, "args": args}})

        if not parts:
            return None
        return {"role": role, "parts": parts}

    def _lower_image(self, part: ImagePart) -> dict[str, Any]:
        if isinstance(part.data, str):
            return {"fileData": {"fileUri": part.data, "mimeType": part.mime}}
        return {
            "inlineData": {
                "mimeType": part.mime,
                "data": base64.b64encode(part.data).decode("ascii"),
            }
        }

    def _lower_tool_choice(self, tool_choice: object) -> str:
        if isinstance(tool_choice, ToolChoiceNone):
            return "NONE"
        if isinstance(tool_choice, (ToolChoiceRequired, ToolChoiceNamed)):
            return "ANY"
        return "AUTO"

    async def _sync(
        self,
        model: str,
        api_key: str,
        body: dict[str, Any],
        timeout: httpx.Timeout,
        request: ProviderRequest,
        key_index: int | None = None,
    ) -> NormalizedChunk:
        url = f"{_BASE_URL}/models/{model}:generateContent"
        headers = {"x-goog-api-key": api_key, "content-type": "application/json"}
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
        finish = "stop"

        for candidate in data.get("candidates", []) or []:
            finish_reason = _map_finish(candidate.get("finishReason", "STOP"))
            if finish_reason != "stop":
                finish = finish_reason
            for part in candidate.get("content", {}).get("parts", []) or []:
                if "text" in part:
                    content_text += part["text"]
                elif "functionCall" in part:
                    function_call = part["functionCall"]
                    args = function_call.get("args", {})
                    tool_uses.append(
                        ToolUsePart(
                            id=f"call_{function_call.get('name', '')}",
                            name=function_call.get("name", ""),
                            arguments=json.dumps(args, ensure_ascii=False),
                        )
                    )

        usage = data.get("usageMetadata", {}) or {}
        return NormalizedChunk(
            content_delta=content_text,
            tool_use_deltas=tuple(tool_uses),
            finish_reason="tool_calls" if tool_uses else finish,
            prompt_tokens=usage.get("promptTokenCount"),
            completion_tokens=usage.get("candidatesTokenCount"),
            telemetry=telemetry,
        )

    async def _stream(
        self,
        model: str,
        api_key: str,
        body: dict[str, Any],
        timeout: httpx.Timeout,
        request: ProviderRequest,
        key_index: int | None = None,
    ) -> AsyncIterator[NormalizedChunk]:
        url = f"{_BASE_URL}/models/{model}:streamGenerateContent?alt=sse"
        headers = {"x-goog-api-key": api_key, "content-type": "application/json"}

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
                if not payload:
                    continue
                try:
                    data = json.loads(payload)
                except json.JSONDecodeError:
                    continue

                chunk_usage = data.get("usageMetadata", {}) or {}
                for candidate in data.get("candidates", []) or []:
                    for part in candidate.get("content", {}).get("parts", []) or []:
                        if "text" in part:
                            text = part["text"]
                            if text:
                                yield NormalizedChunk(content_delta=text, telemetry=telemetry)
                        elif "functionCall" in part:
                            function_call = part["functionCall"]
                            args = function_call.get("args", {})
                            yield NormalizedChunk(
                                tool_use_deltas=(
                                    ToolUsePart(
                                        id=f"call_{function_call.get('name', '')}",
                                        name=function_call.get("name", ""),
                                        arguments=json.dumps(args, ensure_ascii=False),
                                    ),
                                ),
                                telemetry=telemetry,
                            )
                    finish_reason = candidate.get("finishReason")
                    if finish_reason and finish_reason != "FINISH_REASON_UNSPECIFIED":
                        yield NormalizedChunk(
                            finish_reason=_map_finish(finish_reason),
                            prompt_tokens=chunk_usage.get("promptTokenCount"),
                            completion_tokens=chunk_usage.get("candidatesTokenCount"),
                            telemetry=telemetry,
                        )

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

        if status == 401 or "api key not valid" in combined or "unauthenticated" in combined:
            cls = ErrorClass.AUTH_INVALID
        elif status == 403:
            if "billing" in combined or "quota" in combined:
                cls = ErrorClass.PAYMENT_REQUIRED
            else:
                cls = ErrorClass.PROVIDER_BLOCKED
        elif status == 404 or "not found" in combined:
            cls = ErrorClass.MODEL_GONE
        elif status == 429 or "resource_exhausted" in combined or "quota" in combined:
            cls = ErrorClass.RATE_LIMITED
        elif "safety" in combined or "blocked" in combined or "content_filter" in combined:
            cls = ErrorClass.CONTENT_FILTERED
        elif status == 400:
            if (
                "context" in combined
                or "token" in combined
                or "exceeds" in combined
                or "payload size" in combined
            ):
                cls = ErrorClass.CONTEXT_OVERFLOW
            elif "schema" in combined or "response_schema" in combined:
                cls = ErrorClass.SCHEMA_INVALID
            else:
                cls = ErrorClass.BAD_REQUEST
        elif 500 <= status < 600:
            cls = ErrorClass.UPSTREAM_5XX
        else:
            cls = classify_status_only(status)

        return make_classified(cls, body, fields.message, retry_after, telemetry)


def _map_finish(reason: str) -> str:
    return {
        "STOP": "stop",
        "MAX_TOKENS": "length",
        "SAFETY": "content_filter",
        "RECITATION": "content_filter",
        "OTHER": "stop",
    }.get(reason, "stop")
