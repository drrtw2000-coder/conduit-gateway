"""
Model discovery — fetches available model lists from provider APIs.

Phase 2 changes:
  2.1  Single retry with 1s backoff on every _fetch_* call.
  2.2  Discovery results persisted to data/discovery_cache.json.
       On failure, fresh cache (<24h) is used as fallback.
  2.3  Pagination support for OpenAI-compat and Gemini endpoints.
  2.5  Configurable per-provider model filters (include/exclude/max).
"""

from __future__ import annotations

import asyncio
import calendar
import fnmatch
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx

from effects.provider_registry import ProviderEndpoint, get_endpoint
from kernel.identity import (
    ModelName,
    ProviderName,
    RouteKey,
    make_route_key,
)
from ops.http_client import HTTPClient
from state.keys import InMemoryKeyVault
from state.routes import ProvidersConfig

__all__ = [
    "DiscoveryProviderResult",
    "DiscoveryResult",
    "ModelDiscovery",
    "ModelMetadata",
]

log = logging.getLogger(__name__)

_RETRY_ATTEMPTS: Final[int] = 2
_RETRY_BACKOFF_S: Final[float] = 1.0
_CACHE_MAX_AGE_S: Final[float] = 86_400.0  # 24 hours
_PAGINATION_MAX_PAGES: Final[int] = 10
_PAGINATION_MAX_MODELS: Final[int] = 2000


@dataclass(frozen=True, slots=True)
class DiscoveryProviderResult:
    """Per-provider outcome from a single discovery cycle."""

    provider: ProviderName
    status: str  # "ok" | "failed" | "skipped" | "cached"
    model_count: int
    error: str | None = None
    duration_s: float = 0.0


@dataclass(frozen=True, slots=True)
class DiscoveryResult:
    """Aggregate outcome of a full discovery cycle."""

    providers: tuple[DiscoveryProviderResult, ...]
    total_models: int
    live_count: int
    fallback_count: int
    skipped_count: int
    duration_s: float

    def summary_line(self) -> str:
        total_providers = len(self.providers)
        return (
            f"Discovery: {self.live_count}/{total_providers} live, "
            f"{self.fallback_count} fallback, "
            f"{self.skipped_count} skipped | "
            f"{self.total_models} total models | "
            f"{self.duration_s:.1f}s"
        )


@dataclass(frozen=True, slots=True)
class ModelMetadata:
    """Rich metadata extracted from a provider's discovery response.

    Used to enrich route construction beyond what CapabilitiesKB
    static pattern matching can provide.
    """

    context_length: int | None = None
    max_output_tokens: int | None = None
    input_cost_per_1m: float | None = None
    output_cost_per_1m: float | None = None
    supports_tools: bool | None = None
    supports_vision: bool | None = None
    supports_json_mode: bool | None = None
    supports_json_schema: bool | None = None
    supports_reasoning: bool | None = None


class ModelDiscovery:
    """Discovers available models from provider APIs at boot and periodically."""

    def __init__(
        self,
        http: HTTPClient,
        keys: InMemoryKeyVault,
        providers: ProvidersConfig,
        cache_path: Path | None = None,
    ) -> None:
        self._http = http
        self._keys = keys
        self._providers = providers
        self._cache_path = cache_path
        self._last_result: DiscoveryResult | None = None
        # ── 5.1: Metadata store ───────────────────────────────────────
        self._model_metadata: dict[RouteKey, ModelMetadata] = {}
        # ── 5.2: Adaptive refresh scheduling ──────────────────────────
        self._refresh_schedule: dict[ProviderName, float] = {}
        self._change_history: dict[ProviderName, list[int]] = {}

    @property
    def last_result(self) -> DiscoveryResult | None:
        return self._last_result

    @property
    def model_metadata(self) -> dict[RouteKey, ModelMetadata]:
        """Metadata extracted from the last successful discovery cycle."""
        return dict(self._model_metadata)

    def get_next_refresh(self, prov: ProviderName) -> float:
        """Get the next scheduled refresh time for a provider."""
        return self._refresh_schedule.get(prov, 0.0)

    def record_refresh_outcome(
        self,
        prov: ProviderName,
        models_before: int,
        models_after: int,
    ) -> None:
        """Record the outcome of a refresh and compute the next interval.

        Providers that rarely change get longer intervals.
        Providers with frequent churn get shorter intervals.
        """
        changed = abs(models_after - models_before)

        if prov not in self._change_history:
            self._change_history[prov] = []
        history = self._change_history[prov]
        history.append(changed)
        # Keep last 20 observations
        if len(history) > 20:
            history.pop(0)

        # Compute EWMA of change frequency
        ewma = 0.0
        alpha = 0.3
        for c in history:
            ewma = alpha * c + (1 - alpha) * ewma

        # Base interval: 3600s (1 hour)
        # If EWMA is 0 (no changes), extend to 7 days
        # If EWMA is high (frequent changes), shorten to 15 minutes
        base_interval = 3600.0
        if ewma < 0.1:
            interval = 7 * 24 * 3600.0  # 7 days
        elif ewma < 1.0:
            interval = 24 * 3600.0  # 24 hours
        elif ewma < 5.0:
            interval = 4 * 3600.0  # 4 hours
        else:
            interval = max(900.0, base_interval / max(1.0, ewma))

        self._refresh_schedule[prov] = time.time() + interval
        log.debug(
            "Adaptive refresh for %s: %d changes, EWMA=%.2f, next in %.0fs",
            prov,
            changed,
            ewma,
            interval,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def discover(self) -> dict[ProviderName, tuple[ModelName, ...]]:
        """Discover models for all configured providers concurrently."""
        t0 = time.monotonic()

        # ── 3.2: Warm connection pool ─────────────────────────────────
        await self._warm_connections()

        provider_names = list(self._providers.providers.keys())

        # ── 3.3: Concurrency limit ────────────────────────────────────
        sem = asyncio.Semaphore(6)
        provider_results: list[DiscoveryProviderResult] = []

        async def _limited_discover(
            prov: ProviderName,
        ) -> tuple[DiscoveryProviderResult, tuple[ModelName, ...] | None]:
            async with sem:
                t_prov = time.monotonic()
                try:
                    models = await self._discover_provider(prov)
                    dur = time.monotonic() - t_prov
                    if models is not None:
                        return (
                            DiscoveryProviderResult(
                                provider=prov,
                                status="ok",
                                model_count=len(models),
                                duration_s=dur,
                            ),
                            models,
                        )
                    return (
                        DiscoveryProviderResult(
                            provider=prov,
                            status="skipped",
                            model_count=0,
                            duration_s=dur,
                        ),
                        None,
                    )
                except Exception as e:
                    dur = time.monotonic() - t_prov
                    return (
                        DiscoveryProviderResult(
                            provider=prov,
                            status="failed",
                            model_count=0,
                            error=str(e)[:200],
                            duration_s=dur,
                        ),
                        None,
                    )

        coros = [_limited_discover(p) for p in provider_names]
        results_list = await asyncio.gather(*coros, return_exceptions=True)

        results: dict[ProviderName, tuple[ModelName, ...]] = {}
        for prov_name, outcome in zip(provider_names, results_list):
            if isinstance(outcome, BaseException):
                provider_results.append(
                    DiscoveryProviderResult(
                        provider=prov_name,
                        status="failed",
                        model_count=0,
                        error=str(outcome)[:200],
                    )
                )
                log.warning("Discovery task crashed for %s: %s", prov_name, outcome)
                continue
            prov_result, models = outcome
            provider_results.append(prov_result)
            if models is not None:
                results[prov_name] = models

        # ── 4.1: Store structured result ──────────────────────────────
        total_duration = time.monotonic() - t0
        self._last_result = DiscoveryResult(
            providers=tuple(provider_results),
            total_models=sum(len(m) for m in results.values()),
            live_count=sum(1 for pr in provider_results if pr.status == "ok"),
            fallback_count=sum(1 for pr in provider_results if pr.status in ("failed", "cached")),
            skipped_count=sum(1 for pr in provider_results if pr.status == "skipped"),
            duration_s=total_duration,
        )

        # ── 2.2: Persist successful results to cache ──────────────────
        if results and self._cache_path is not None:
            self._persist_cache(results)

        return results

    async def _warm_connections(self) -> None:
        """Send lightweight HEAD requests to warm the httpx connection pool.

        This forces TCP+TLS handshakes to complete before the actual GET
        requests fire, preventing the thundering herd of TLS negotiations
        that previously added 200-800ms per provider on cold boot.
        """
        tasks = []
        for prov in self._providers.providers:
            endpoint = get_endpoint(prov)
            if endpoint and endpoint.discovery_url:
                # Short timeout for warming; failures are silently ignored.
                tasks.append(
                    self._http.head(
                        endpoint.discovery_url,
                        timeout=min(3.0, endpoint.discovery_timeout_s),
                    )
                )
        if tasks:
            log.debug("Warming %d discovery connections...", len(tasks))
            await asyncio.gather(*tasks, return_exceptions=True)

    # ------------------------------------------------------------------
    # Cache: persist and load
    # ------------------------------------------------------------------

    def _persist_cache(
        self,
        results: dict[ProviderName, tuple[ModelName, ...]],
    ) -> None:
        """Write discovery results to disk for warm-start fallback."""
        assert self._cache_path is not None
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 1,
                "discovered_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "providers": {
                    str(prov): {
                        "models": [str(m) for m in models],
                        "status": "ok",
                    }
                    for prov, models in results.items()
                },
            }
            tmp = self._cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self._cache_path)
            log.debug(
                "Discovery cache persisted: %d providers, %d total models",
                len(results),
                sum(len(m) for m in results.values()),
            )
        except Exception:
            log.exception("Failed to persist discovery cache")

    def _load_cache(self) -> dict[ProviderName, tuple[ModelName, ...]]:
        """Load cached discovery results if fresh (<24h)."""
        if self._cache_path is None or not self._cache_path.exists():
            return {}
        try:
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
            if data.get("version") != 1:
                return {}

            # Check freshness
            discovered_at = data.get("discovered_at", "")
            if discovered_at:
                try:
                    ts = calendar.timegm(time.strptime(discovered_at, "%Y-%m-%dT%H:%M:%SZ"))
                    age = time.time() - ts
                    if age > _CACHE_MAX_AGE_S:
                        log.debug("Discovery cache stale (%.0fs old); ignoring", age)
                        return {}
                except (ValueError, OverflowError):
                    pass

            results: dict[ProviderName, tuple[ModelName, ...]] = {}
            for prov_str, info in data.get("providers", {}).items():
                if info.get("status") != "ok":
                    continue
                models = info.get("models", [])
                if models:
                    results[ProviderName(prov_str)] = tuple(ModelName(m) for m in models)

            if results:
                log.info(
                    "Discovery cache loaded: %d providers, %d total models",
                    len(results),
                    sum(len(m) for m in results.values()),
                )
            return results
        except Exception:
            log.exception("Failed to load discovery cache")
            return {}

    def get_cached_models(
        self,
        prov: ProviderName,
    ) -> tuple[ModelName, ...] | None:
        """Get cached models for a single provider (used as fallback)."""
        cache = self._load_cache()
        return cache.get(prov)

    # ------------------------------------------------------------------
    # Per-provider dispatch
    # ------------------------------------------------------------------

    async def _discover_provider(
        self,
        prov: ProviderName,
    ) -> tuple[ModelName, ...] | None:
        entry = self._providers.providers.get(prov)
        if entry is None:
            return None

        endpoint = get_endpoint(prov)
        if endpoint is None:
            log.debug("Discovery skipped for %s: no endpoint in registry.", prov)
            return None

        if endpoint.discovery_url is None:
            if prov == ProviderName("GitHub"):
                log.debug("Discovery skipped for GitHub: service retired July 2026.")
            elif prov == ProviderName("Anthropic"):
                log.debug("Discovery skipped for Anthropic: no public models endpoint.")
            return None

        # Key selection via KeyVault
        api_key: str | None = None
        if not entry.public:
            try:
                lease = self._keys.pick(prov)
                api_key = lease.api_key
            except Exception:
                log.debug("Discovery skipped for %s: no usable key in vault.", prov)
                return None

        if endpoint.requires_key_for_discovery and not api_key:
            log.debug(
                "Discovery skipped for %s: requires API key but none available.",
                prov,
            )
            return None

        if not entry.public and not api_key:
            log.debug("Discovery skipped for %s: no API keys configured.", prov)
            return None

        # Dispatch to provider-specific fetcher
        if prov in (ProviderName("Gemini"), ProviderName("GeminiPro")):
            models = await self._fetch_gemini(api_key, endpoint)
        elif prov == ProviderName("OpenRouter"):
            models = await self._fetch_openrouter(api_key, endpoint)
        elif prov == ProviderName("LLM7"):
            models = await self._fetch_llm7(api_key, endpoint)
        elif prov == ProviderName("AionLabs"):
            models = await self._fetch_aionlabs(api_key, endpoint)
        elif prov == ProviderName("Kilo"):
            models = await self._fetch_kilo(api_key, endpoint)
        else:
            models = await self._fetch_openai_compat(prov, api_key, endpoint)

        # ── 2.5: Apply configurable filters ───────────────────────────
        if models is not None:
            models = self._apply_filters(models, entry)

        return models

    # ------------------------------------------------------------------
    # 2.5: Configurable model filters
    # ------------------------------------------------------------------

    def _apply_filters(
        self,
        models: tuple[ModelName, ...],
        entry: object,
    ) -> tuple[ModelName, ...]:
        """Apply include/exclude patterns and max_models cap."""
        filters = getattr(entry, "discovery_filters", None)
        if filters is None:
            return models

        result = list(models)

        # Include patterns: if specified, only keep matching models
        include = getattr(filters, "include_patterns", ())
        if include:
            result = [m for m in result if any(fnmatch.fnmatch(str(m), p) for p in include)]

        # Exclude patterns: remove matching models
        exclude = getattr(filters, "exclude_patterns", ())
        if exclude:
            result = [m for m in result if not any(fnmatch.fnmatch(str(m), p) for p in exclude)]

        # Max models cap
        max_models = getattr(filters, "max_models", None)
        if max_models is not None and len(result) > max_models:
            result = result[:max_models]

        return tuple(result)

    # ------------------------------------------------------------------
    # 2.1 + 2.3: OpenAI-compatible discovery with retry and pagination
    # ------------------------------------------------------------------

    async def _fetch_openai_compat(
        self,
        prov: ProviderName,
        api_key: str | None,
        endpoint: ProviderEndpoint,
    ) -> tuple[ModelName, ...] | None:
        assert endpoint.discovery_url is not None
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

        # ── 2.1: Retry loop ───────────────────────────────────────────
        for attempt in range(_RETRY_ATTEMPTS):
            try:
                models = await self._fetch_openai_compat_pages(
                    endpoint.discovery_url,
                    headers,
                    endpoint.discovery_timeout_s,
                    prov,
                )
                log.info("Discovered %d models for %s", len(models), prov)
                return tuple(models)
            except httpx.HTTPStatusError as e:
                if e.response.status_code in (401, 403, 404):
                    log.debug(
                        "Discovery for %s returned HTTP %s. Falling back to static config.",
                        prov,
                        e.response.status_code,
                    )
                    return None
                if attempt < _RETRY_ATTEMPTS - 1:
                    log.debug(
                        "Discovery for %s failed (HTTP %s), retrying in %.0fs",
                        prov,
                        e.response.status_code,
                        _RETRY_BACKOFF_S,
                    )
                    await asyncio.sleep(_RETRY_BACKOFF_S)
                    continue
                log.warning(
                    "Discovery failed for %s (HTTP %s). Falling back to static config.",
                    prov,
                    e.response.status_code,
                )
                return None
            except httpx.ConnectError as e:
                if attempt < _RETRY_ATTEMPTS - 1:
                    log.debug(
                        "Discovery connection failed for %s, retrying in %.0fs",
                        prov,
                        _RETRY_BACKOFF_S,
                    )
                    await asyncio.sleep(_RETRY_BACKOFF_S)
                    continue
                log.debug(
                    "Discovery connection failed for %s: %s. Falling back to static config.",
                    prov,
                    e,
                )
                return None
            except Exception as e:
                if attempt < _RETRY_ATTEMPTS - 1:
                    await asyncio.sleep(_RETRY_BACKOFF_S)
                    continue
                log.warning(
                    "Discovery failed for %s: %s. Falling back to static config.",
                    prov,
                    e,
                )
                return None
        return None

    async def _fetch_openai_compat_pages(
        self,
        discovery_url: str,
        headers: dict[str, str],
        timeout: float,
        provider: ProviderName,
    ) -> list[ModelName]:
        """Fetch all pages of an OpenAI-compat /models endpoint,
        extracting rich metadata for each model."""
        models: list[ModelName] = []
        url: str | None = discovery_url
        page_count = 0

        while url and page_count < _PAGINATION_MAX_PAGES:
            resp = await self._http.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()

            for m in data.get("data", []):
                if not isinstance(m, dict) or "id" not in m:
                    continue
                model_id = ModelName(m["id"])
                models.append(model_id)

                # ── 5.1: Extract metadata ─────────────────────────────
                meta = self._extract_metadata(m)
                if meta is not None:
                    route_key = make_route_key(provider, model_id)
                    self._model_metadata[route_key] = meta

            page_count += 1

            # Check for pagination cursor
            next_cursor = data.get("after") or data.get("next_page") or data.get("cursor")
            if next_cursor and isinstance(next_cursor, str):
                separator = "&" if "?" in discovery_url else "?"
                url = f"{discovery_url}{separator}after={next_cursor}"
            else:
                url = None

            if len(models) >= _PAGINATION_MAX_MODELS:
                log.warning(
                    "Pagination safety cap reached (%d models); stopping",
                    _PAGINATION_MAX_MODELS,
                )
                break

        return models

    def _extract_metadata(self, raw: dict) -> ModelMetadata | None:
        """Extract rich metadata from a single model entry in a discovery response.

        Handles multiple provider formats:
        - OpenRouter: context_length, pricing.prompt/completion, supported_parameters
        - Together: context_length, pricing.input/output
        - Generic: context_length, max_tokens
        """
        context_length = None
        max_output = None
        input_cost = None
        output_cost = None
        supports_tools = None
        supports_vision = None
        supports_json_mode = None
        supports_json_schema = None
        supports_reasoning = None

        # Context length
        if "context_length" in raw:
            try:
                context_length = int(raw["context_length"])
            except (ValueError, TypeError):
                pass
        elif "context_window" in raw:
            try:
                context_length = int(raw["context_window"])
            except (ValueError, TypeError):
                pass

        # Max output tokens
        if "max_output_tokens" in raw:
            try:
                max_output = int(raw["max_output_tokens"])
            except (ValueError, TypeError):
                pass
        elif "max_tokens" in raw:
            try:
                max_output = int(raw["max_tokens"])
            except (ValueError, TypeError):
                pass

        # Pricing — multiple formats
        pricing = raw.get("pricing")
        if isinstance(pricing, dict):
            # OpenRouter format: pricing.prompt / pricing.completion (strings)
            if "prompt" in pricing:
                try:
                    input_cost = float(pricing["prompt"]) * 1_000_000
                except (ValueError, TypeError):
                    pass
            if "completion" in pricing:
                try:
                    output_cost = float(pricing["completion"]) * 1_000_000
                except (ValueError, TypeError):
                    pass
            # Together format: pricing.input / pricing.output (per-token floats)
            if "input" in pricing:
                try:
                    input_cost = float(pricing["input"]) * 1_000_000
                except (ValueError, TypeError):
                    pass
            if "output" in pricing:
                try:
                    output_cost = float(pricing["output"]) * 1_000_000
                except (ValueError, TypeError):
                    pass

        # Supported parameters / capabilities
        supported = raw.get("supported_parameters") or raw.get("capabilities") or []
        if isinstance(supported, list):
            supported_lower = {str(s).lower() for s in supported}
            supports_tools = any(
                k in supported_lower for k in ("tools", "function_calling", "tool_use")
            )
            supports_vision = any(k in supported_lower for k in ("vision", "image", "multimodal"))
            supports_json_mode = any(
                k in supported_lower for k in ("json_mode", "json_object", "response_format")
            )
            supports_json_schema = any(
                k in supported_lower for k in ("json_schema", "structured_outputs")
            )
            supports_reasoning = any(
                k in supported_lower for k in ("reasoning", "chain_of_thought", "thinking")
            )

        # Only return metadata if we found something useful
        if all(
            v is None
            for v in (
                context_length,
                max_output,
                input_cost,
                output_cost,
                supports_tools,
                supports_vision,
                supports_json_mode,
                supports_json_schema,
                supports_reasoning,
            )
        ):
            return None

        return ModelMetadata(
            context_length=context_length,
            max_output_tokens=max_output,
            input_cost_per_1m=input_cost,
            output_cost_per_1m=output_cost,
            supports_tools=supports_tools,
            supports_vision=supports_vision,
            supports_json_mode=supports_json_mode,
            supports_json_schema=supports_json_schema,
            supports_reasoning=supports_reasoning,
        )

    # ------------------------------------------------------------------
    # OpenRouter (filters :free models)
    # ------------------------------------------------------------------

    async def _fetch_openrouter(
        self,
        api_key: str | None,
        endpoint: ProviderEndpoint,
    ) -> tuple[ModelName, ...] | None:
        assert endpoint.discovery_url is not None
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

        for attempt in range(_RETRY_ATTEMPTS):
            try:
                resp = await self._http.get(
                    endpoint.discovery_url,
                    headers=headers,
                    timeout=endpoint.discovery_timeout_s,
                )
                resp.raise_for_status()
                data = resp.json()
                models = [
                    ModelName(m["id"])
                    for m in data.get("data", [])
                    if isinstance(m, dict) and m.get("id", "").endswith(":free")
                ]
                log.info("Discovered %d FREE models for OpenRouter", len(models))
                return tuple(models)
            except httpx.HTTPStatusError as e:
                if attempt < _RETRY_ATTEMPTS - 1:
                    await asyncio.sleep(_RETRY_BACKOFF_S)
                    continue
                log.debug(
                    "Discovery failed for OpenRouter (HTTP %s). Falling back to static config.",
                    e.response.status_code,
                )
                return None
            except Exception as e:
                if attempt < _RETRY_ATTEMPTS - 1:
                    await asyncio.sleep(_RETRY_BACKOFF_S)
                    continue
                log.debug(
                    "Discovery failed for OpenRouter: %s. Falling back to static config.",
                    e,
                )
                return None
        return None

    # ------------------------------------------------------------------
    # Kilo (filters "free" suffix)
    # ------------------------------------------------------------------

    async def _fetch_kilo(
        self,
        api_key: str | None,
        endpoint: ProviderEndpoint,
    ) -> tuple[ModelName, ...] | None:
        models = await self._fetch_openai_compat(ProviderName("Kilo"), api_key, endpoint)
        if models is None:
            return None
        filtered = [m for m in models if str(m).endswith("free")]
        log.info("Discovered %d FREE models for Kilo", len(filtered))
        return tuple(filtered)

    # ------------------------------------------------------------------
    # 2.3: Gemini with pagination (pageToken)
    # ------------------------------------------------------------------

    async def _fetch_gemini(
        self,
        api_key: str | None,
        endpoint: ProviderEndpoint,
    ) -> tuple[ModelName, ...] | None:
        if not api_key:
            return None
        assert endpoint.discovery_url is not None

        headers = {"x-goog-api-key": api_key}

        for attempt in range(_RETRY_ATTEMPTS):
            try:
                models = await self._fetch_gemini_pages(
                    endpoint.discovery_url,
                    headers,
                    endpoint.discovery_timeout_s,
                )
                log.info("Discovered %d models for Gemini", len(models))
                return tuple(models)
            except httpx.HTTPStatusError as e:
                if attempt < _RETRY_ATTEMPTS - 1:
                    await asyncio.sleep(_RETRY_BACKOFF_S)
                    continue
                log.debug(
                    "Gemini discovery failed (HTTP %s). Falling back to static config.",
                    e.response.status_code,
                )
                return None
            except Exception as e:
                if attempt < _RETRY_ATTEMPTS - 1:
                    await asyncio.sleep(_RETRY_BACKOFF_S)
                    continue
                log.warning(
                    "Gemini discovery failed: %s. Falling back to static config.",
                    e,
                )
                return None
        return None

    async def _fetch_gemini_pages(
        self,
        discovery_url: str,
        headers: dict[str, str],
        timeout: float,
    ) -> list[ModelName]:
        """Fetch all pages of the Gemini models endpoint using pageToken."""
        models: list[ModelName] = []
        page_token: str | None = None
        page_count = 0

        while page_count < _PAGINATION_MAX_PAGES:
            url = discovery_url
            if page_token:
                separator = "&" if "?" in url else "?"
                url = f"{url}{separator}pageToken={page_token}"

            resp = await self._http.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()

            page_models = [
                ModelName(m["name"].replace("models/", ""))
                for m in data.get("models", [])
                if isinstance(m, dict)
                and "generateContent" in m.get("supportedGenerationMethods", [])
            ]
            models.extend(page_models)
            page_count += 1

            # Check for next page
            page_token = data.get("nextPageToken")
            if not page_token:
                break

            if len(models) >= _PAGINATION_MAX_MODELS:
                log.warning(
                    "Gemini pagination safety cap reached (%d models)",
                    _PAGINATION_MAX_MODELS,
                )
                break

        return models

    # ------------------------------------------------------------------
    # LLM7
    # ------------------------------------------------------------------

    async def _fetch_llm7(
        self,
        api_key: str | None,
        endpoint: ProviderEndpoint,
    ) -> tuple[ModelName, ...] | None:
        assert endpoint.discovery_url is not None
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

        for attempt in range(_RETRY_ATTEMPTS):
            try:
                resp = await self._http.get(
                    endpoint.discovery_url,
                    headers=headers,
                    timeout=endpoint.discovery_timeout_s,
                )
                resp.raise_for_status()
                data = resp.json()
                models: list[ModelName] = []
                if isinstance(data, list):
                    for m in data:
                        if isinstance(m, str):
                            models.append(ModelName(m))
                        elif isinstance(m, dict) and "id" in m:
                            models.append(ModelName(m["id"]))
                elif isinstance(data, dict):
                    models = [
                        ModelName(m["id"])
                        for m in data.get("data", [])
                        if isinstance(m, dict) and "id" in m
                    ]
                log.info("Discovered %d models for LLM7", len(models))
                return tuple(models)
            except httpx.HTTPStatusError as e:
                if attempt < _RETRY_ATTEMPTS - 1:
                    await asyncio.sleep(_RETRY_BACKOFF_S)
                    continue
                log.debug(
                    "Discovery failed for LLM7 (HTTP %s). Falling back to static config.",
                    e.response.status_code,
                )
                return None
            except Exception as e:
                if attempt < _RETRY_ATTEMPTS - 1:
                    await asyncio.sleep(_RETRY_BACKOFF_S)
                    continue
                log.debug(
                    "Discovery failed for LLM7: %s. Falling back to static config.",
                    e,
                )
                return None
        return None

    # ------------------------------------------------------------------
    # AionLabs
    # ------------------------------------------------------------------

    async def _fetch_aionlabs(
        self,
        api_key: str | None,
        endpoint: ProviderEndpoint,
    ) -> tuple[ModelName, ...] | None:
        assert endpoint.discovery_url is not None
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

        for attempt in range(_RETRY_ATTEMPTS):
            try:
                resp = await self._http.get(
                    endpoint.discovery_url,
                    headers=headers,
                    timeout=endpoint.discovery_timeout_s,
                )
                resp.raise_for_status()
                data = resp.json()
                models: list[ModelName] = []
                if isinstance(data, dict) and "models" in data:
                    for m in data["models"]:
                        if isinstance(m, dict) and "id" in m:
                            models.append(ModelName(m["id"]))
                elif isinstance(data, dict) and "data" in data:
                    models = [
                        ModelName(m["id"])
                        for m in data["data"]
                        if isinstance(m, dict) and "id" in m
                    ]
                log.info("Discovered %d models for AionLabs", len(models))
                return tuple(models)
            except httpx.HTTPStatusError as e:
                if attempt < _RETRY_ATTEMPTS - 1:
                    await asyncio.sleep(_RETRY_BACKOFF_S)
                    continue
                log.debug(
                    "Discovery failed for AionLabs (HTTP %s). Falling back to static config.",
                    e.response.status_code,
                )
                return None
            except Exception as e:
                if attempt < _RETRY_ATTEMPTS - 1:
                    await asyncio.sleep(_RETRY_BACKOFF_S)
                    continue
                log.debug(
                    "Discovery failed for AionLabs: %s. Falling back to static config.",
                    e,
                )
                return None
        return None
