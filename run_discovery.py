"""
Run only the model-discovery suite — WITHOUT booting the Conduit gateway.

The live model-discovery component (``effects.discovery.ModelDiscovery``) is
self-contained and depends solely on:

  * an HTTPClient (here: LoopScopedHTTPClient, same as production boot)
  * an InMemoryKeyVault keyed by provider
  * a ProvidersConfig loaded from config/providers.yaml
  * an optional cache path (data/discovery_cache.json)

It does NOT need the FastAPI app, the BackgroundLoop boot task, telemetry,
StateBus, or the orchestration layer. The conduit merely triggers the very
same ``discovery.discover()`` call we make here.

Usage:
    py run_discovery.py                    # ALL providers
    py run_discovery.py Groq Cerebras     # a subset of providers
    py run_discovery.py Groq --debug      # verbose logs
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

import httpx

from effects.discovery import ModelDiscovery
from kernel.identity import ModelName, ProviderName
from ops.http_client import LoopScopedHTTPClient
from state.keys import InMemoryKeyVault, ProviderKeyConfig
from state.routes import ProvidersConfig

log = logging.getLogger("run_discovery")


def _hydrate_env(env_path: Path = Path(".env")) -> None:
    """Load .env into os.environ so providers.yaml env_keys resolve.

    ProvidersConfig.load reads provider API keys straight from os.environ
    (the env_keys declared in providers.yaml), so they must be present in the
    process environment before the config is loaded.
    """
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


def _build_key_vault(providers_cfg: ProvidersConfig) -> InMemoryKeyVault:
    configs: dict[ProviderName, ProviderKeyConfig] = {}
    for prov_name, entry in providers_cfg.providers.items():
        configs[prov_name] = ProviderKeyConfig(
            provider=prov_name,
            api_keys=entry.api_keys,
            public=entry.public,
        )
    return InMemoryKeyVault(configs)


def _prune_config(
    providers_cfg: ProvidersConfig,
    keep: set[ProviderName],
) -> ProvidersConfig:
    return ProvidersConfig(
        providers={k: v for k, v in providers_cfg.providers.items() if k in keep},
        keyed_models={k: v for k, v in providers_cfg.keyed_models.items() if k in keep},
    )


async def _run(
    providers_cfg: ProvidersConfig,
    keys: InMemoryKeyVault,
    cache_path: Path,
) -> None:
    per_host_limits = httpx.Limits(
        max_connections=500,
        max_keepalive_connections=100,
        keepalive_expiry=30.0,
    )
    http = LoopScopedHTTPClient(
        timeout=httpx.Timeout(60.0, connect=10.0),
        limits=per_host_limits,
    )

    discovery = ModelDiscovery(http, keys, providers_cfg, cache_path=cache_path)
    log.info(
        "Running discovery for %d provider(s): %s",
        len(providers_cfg.providers),
        ", ".join(sorted(str(p) for p in providers_cfg.providers)),
    )
    try:
        found: dict[ProviderName, tuple[ModelName, ...]] = await discovery.discover()
    finally:
        await http.aclose()

    last = discovery.last_result
    if last is None:
        print("No discovery result captured.")
        return

    print()
    print("=" * 70)
    print(last.summary_line())
    print("-" * 70)
    status_label = {
        "ok": "  ok",
        "skipped": "skip",
        "failed": "FAIL",
        "cached": "cach",
    }
    for pr in last.providers:
        mark = status_label.get(pr.status, "????")
        suffix = f"  -- {pr.error}" if pr.error else ""
        print(
            f"[{mark}] {pr.provider!s:<24} {pr.model_count:>5} models "
            f"({pr.duration_s:5.1f}s){suffix}"
        )
    print("=" * 70)

    if found:
        for prov in sorted(found):
            models = found[prov]
            print(f"\n{prov!s} - {len(models)} model(s):")
            for m in models:
                print(f"    {m!s}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run the model-discovery suite without the conduit.",
    )
    ap.add_argument(
        "providers",
        nargs="*",
        help="Restrict discovery to these provider names (default: all).",
    )
    ap.add_argument(
        "--cache-dir",
        default="data",
        help="Directory holding discovery_cache.json (default: data).",
    )
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(levelname)-8s %(name)s %(message)s",
    )
    if not args.debug:
        logging.getLogger("effects.discovery").setLevel(logging.WARNING)
        # httpx logs every request/response at INFO. At that level the
        # connection-warm-up HEAD phase (effects/discovery._warm_connections)
        # surfaces benign "405 Method Not Allowed" lines — GET-only /models
        # endpoints reject HEAD, yet the HEAD still warms the connection and
        # the subsequent GET always succeeds. Silence those INFO request logs
        # unless --debug is requested, so normal runs show real diagnostics only.
        logging.getLogger("httpx").setLevel(logging.WARNING)

    _hydrate_env(Path(".env"))

    providers_cfg = ProvidersConfig.load(Path("config") / "providers.yaml")

    if args.providers:
        keep = {ProviderName(n) for n in args.providers}
        providers_cfg = _prune_config(providers_cfg, keep)

    keys = _build_key_vault(providers_cfg)
    cache_path = Path(args.cache_dir) / "discovery_cache.json"

    try:
        asyncio.run(_run(providers_cfg, keys, cache_path))
    except KeyboardInterrupt:
        print("\nAborted.")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
