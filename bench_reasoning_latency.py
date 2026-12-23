#!/usr/bin/env python3
"""
Compare latency: reasoning (thinking) vs non-reasoning for hybrid models
like Qwen3 / Qwen3.5 / Qwen3.6.

Many of these models default to *thinking* mode. Non-thinking is usually
toggled per-request via:

  - chat_template_kwargs.enable_thinking  (vLLM / SGLang / many OpenAI-compat)
  - enable_thinking                       (DashScope / some gateways)
  - /think  vs  /nothink                  (Qwen soft switch in the user text)

IMPORTANT about this repo's proxy (:1338):
  The OpenAI frontend currently builds a *canonical* body and does NOT
  forward unknown fields (enable_thinking, chat_template_kwargs). So for
  a true mode A/B, point --base-url at the *provider* (OpenRouter, Groq,
  ModelScope, local vLLM, etc.), not the proxy — unless you only want the
  prompt soft-switch (/think vs /nothink), which still works through any
  OpenAI chat endpoint.

Examples:
  # Direct OpenRouter (recommended for real toggle)
  uv run python bench_reasoning_latency.py \\
    --base-url https://openrouter.ai/api/v1 \\
    --api-key $env:OPENROUTER_API_KEY \\
    --model qwen/qwen3-32b \\
    --runs 5

  # Local proxy with prompt soft-switch only
  uv run python bench_reasoning_latency.py \\
    --base-url http://127.0.0.1:1338/v1 \\
    --model qwen/qwen3-32b \\
    --method prompt

  # Explicit 27B-class id (whatever your host exposes)
  uv run python bench_reasoning_latency.py \\
    --model Qwen/Qwen3-27B \\
    --method both --runs 3 --stream
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_PROMPT = (
    "A farmer has 17 sheep. All but 9 run away. How many are left? Answer with one short sentence."
)

# Qwen docs often recommend different sampling for each mode.
THINKING_SAMPLING = {"temperature": 0.6, "top_p": 0.95}
NON_THINKING_SAMPLING = {"temperature": 0.7, "top_p": 0.8}


@dataclass
class Trial:
    mode: str  # "thinking" | "non_thinking"
    method: str
    ok: bool
    total_ms: float
    ttft_ms: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_chars: int = 0
    content_chars: int = 0
    content_preview: str = ""
    error: str = ""
    raw_keys: list[str] = field(default_factory=list)


def percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (p / 100.0)
    f = int(math.floor(k))
    c = min(f + 1, len(s) - 1)
    return s[f] + (k - f) * (s[c] - s[f])


def load_dotenv_key(*names: str) -> str | None:
    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k in names and v:
                return v
    for n in names:
        if os.environ.get(n):
            return os.environ[n]
    return None


def build_payload(
    *,
    model: str,
    prompt: str,
    thinking: bool,
    method: str,
    max_tokens: int,
    stream: bool,
    effort_on: str = "default",
    effort_off: str = "none",
) -> dict[str, Any]:
    """
    method:
      body   — Groq-style reasoning_effort / reasoning_format (preferred for Qwen 3.6)
      prompt — append /think or /nothink (Qwen3 soft switch; unreliable on 3.6)
      both   — body + prompt
      groq   — alias for body with Groq Qwen 3.6 params
    """
    if method == "groq":
        method = "body"

    user = prompt
    if method in ("prompt", "both"):
        # Qwen soft switch (works for some Qwen3 hosts; 3.6 on Groq ignores it).
        tag = "/think" if thinking else "/nothink"
        user = f"{prompt}\n\n{tag}"

    sampling = THINKING_SAMPLING if thinking else NON_THINKING_SAMPLING
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "stream": stream,
        "temperature": sampling["temperature"],
        "top_p": sampling["top_p"],
    }

    if method in ("body", "both"):
        # Groq docs: Qwen 3.6 27B uses none | default.
        # GPT-OSS uses low | medium | high (map thinking→high).
        payload["reasoning_effort"] = effort_on if thinking else effort_off
        # Hide CoT in the body when measuring pure answer latency; still
        # generates reasoning tokens if effort is on — use effort=none to
        # actually disable generation.
        payload["reasoning_format"] = "raw" if thinking else "hidden"

    if stream:
        payload["stream_options"] = {"include_usage": True}

    return payload


def _extract_message_fields(msg: dict[str, Any]) -> tuple[str, str]:
    """Return (content, reasoning_text) from a variety of provider shapes."""
    content = msg.get("content") or ""
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)

    reasoning = ""
    for key in (
        "reasoning_content",
        "reasoning",
        "thinking",
        "reasoning_text",
    ):
        val = msg.get(key)
        if isinstance(val, str) and val:
            reasoning = val
            break

    # Some providers put thinking in content as <think>...</think>
    if not reasoning and "<think>" in content.lower():
        # crude extract for stats only
        low = content.lower()
        start = low.find("<think>")
        end = low.find("</think>")
        if start >= 0 and end > start:
            reasoning = content[start : end + len("</think>")]

    return content, reasoning


def run_once_sync(
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    mode: str,
    method: str,
    timeout: float,
) -> Trial:
    t0 = time.perf_counter()
    try:
        resp = client.post(url, json=payload, headers=headers, timeout=timeout)
        total_ms = (time.perf_counter() - t0) * 1000
        if resp.status_code >= 400:
            return Trial(
                mode=mode,
                method=method,
                ok=False,
                total_ms=total_ms,
                error=f"HTTP {resp.status_code}: {resp.text[:300]}",
            )
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content, reasoning = _extract_message_fields(msg)
        usage = data.get("usage") or {}
        return Trial(
            mode=mode,
            method=method,
            ok=True,
            total_ms=total_ms,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            reasoning_chars=len(reasoning),
            content_chars=len(content),
            content_preview=content.strip().replace("\n", " ")[:120],
            raw_keys=sorted(msg.keys()),
        )
    except Exception as exc:
        return Trial(
            mode=mode,
            method=method,
            ok=False,
            total_ms=(time.perf_counter() - t0) * 1000,
            error=str(exc)[:300],
        )


def run_once_stream(
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    mode: str,
    method: str,
    timeout: float,
) -> Trial:
    t0 = time.perf_counter()
    ttft: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    prompt_tokens = 0
    completion_tokens = 0
    msg_keys: set[str] = set()

    try:
        with client.stream("POST", url, json=payload, headers=headers, timeout=timeout) as resp:
            if resp.status_code >= 400:
                body = resp.read()
                return Trial(
                    mode=mode,
                    method=method,
                    ok=False,
                    total_ms=(time.perf_counter() - t0) * 1000,
                    error=f"HTTP {resp.status_code}: {body.decode('utf-8', errors='ignore')[:300]}",
                )
            for line in resp.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data = line[6:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                    prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                    completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                msg_keys.update(delta.keys())
                piece = delta.get("content") or ""
                rpiece = (
                    delta.get("reasoning_content")
                    or delta.get("reasoning")
                    or delta.get("thinking")
                    or ""
                )
                if (piece or rpiece) and ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000
                if piece:
                    content_parts.append(piece)
                if rpiece:
                    reasoning_parts.append(rpiece)

        total_ms = (time.perf_counter() - t0) * 1000
        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)
        return Trial(
            mode=mode,
            method=method,
            ok=True,
            total_ms=total_ms,
            ttft_ms=ttft,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            reasoning_chars=len(reasoning),
            content_chars=len(content),
            content_preview=content.strip().replace("\n", " ")[:120],
            raw_keys=sorted(msg_keys),
        )
    except Exception as exc:
        return Trial(
            mode=mode,
            method=method,
            ok=False,
            total_ms=(time.perf_counter() - t0) * 1000,
            error=str(exc)[:300],
        )


def summarize(label: str, trials: list[Trial]) -> None:
    ok = [t for t in trials if t.ok]
    fail = [t for t in trials if not t.ok]
    print(f"\n=== {label}  ({len(ok)}/{len(trials)} ok) ===")
    if fail:
        for t in fail[:3]:
            print(f"  FAIL  {t.error}")
        if len(fail) > 3:
            print(f"  ... {len(fail) - 3} more failures")
    if not ok:
        return
    totals = [t.total_ms for t in ok]
    ttfts = [t.ttft_ms for t in ok if t.ttft_ms is not None]
    comps = [t.completion_tokens for t in ok if t.completion_tokens]
    rchars = [t.reasoning_chars for t in ok]
    print(
        f"  total_ms   mean={statistics.mean(totals):8.1f}  "
        f"p50={percentile(totals, 50):8.1f}  "
        f"p95={percentile(totals, 95):8.1f}  "
        f"min={min(totals):8.1f}  max={max(totals):8.1f}"
    )
    if ttfts:
        print(
            f"  ttft_ms    mean={statistics.mean(ttfts):8.1f}  "
            f"p50={percentile(ttfts, 50):8.1f}  "
            f"p95={percentile(ttfts, 95):8.1f}"
        )
    if comps:
        print(f"  completion_tokens  mean={statistics.mean(comps):6.1f}  sum={sum(comps)}")
    print(
        f"  reasoning_chars    mean={statistics.mean(rchars):6.1f}  "
        f"(>0 on {sum(1 for c in rchars if c > 0)}/{len(rchars)} runs)"
    )
    print(f"  sample             {ok[0].content_preview!r}")
    if ok[0].raw_keys:
        print(f"  message/delta keys {ok[0].raw_keys}")


def compare(thinking: list[Trial], non: list[Trial]) -> None:
    t_ok = [t.total_ms for t in thinking if t.ok]
    n_ok = [t.total_ms for t in non if t.ok]
    if not t_ok or not n_ok:
        print("\n=== comparison skipped (need successes on both sides) ===")
        return
    tm, nm = statistics.mean(t_ok), statistics.mean(n_ok)
    ratio = tm / nm if nm else float("inf")
    print("\n=== comparison (mean total latency) ===")
    print(f"  thinking     {tm:8.1f} ms")
    print(f"  non_thinking {nm:8.1f} ms")
    print(f"  thinking / non_thinking = {ratio:.2f}x")
    if ratio > 1.15:
        print("  → thinking is slower (expected for chain-of-thought).")
    elif ratio < 0.85:
        print("  → non_thinking slower — toggle may not have taken effect.")
    else:
        print("  → similar latency — check reasoning_chars / sample output;")
        print("    if both modes look identical, the host ignored the toggle.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--base-url",
        default=os.environ.get("BENCH_BASE_URL", "http://127.0.0.1:1338/v1"),
        help="OpenAI-compatible base URL (…/v1). Default: local proxy.",
    )
    p.add_argument(
        "--api-key",
        default=None,
        help="Bearer token (or set OPENROUTER_API_KEY / GROQ_API_KEY / OPENAI_API_KEY).",
    )
    p.add_argument(
        "--model",
        default=os.environ.get("BENCH_MODEL", "qwen/qwen3-32b"),
        help="Model id as the host expects it.",
    )
    p.add_argument(
        "--method",
        choices=("body", "prompt", "both", "groq"),
        default="groq",
        help=(
            "How to toggle thinking. "
            "'groq'/'body' = reasoning_effort (none|default) — required for Qwen 3.6 on Groq. "
            "'prompt' = /think|/nothink soft switch."
        ),
    )
    p.add_argument(
        "--effort-on",
        default="default",
        help="reasoning_effort when thinking (default|low|medium|high).",
    )
    p.add_argument(
        "--effort-off",
        default="none",
        help="reasoning_effort when non-thinking (none for Qwen 3.6).",
    )
    p.add_argument("--runs", type=int, default=3, help="Trials per mode (after warmup).")
    p.add_argument("--warmup", type=int, default=1, help="Discarded warmup trials per mode.")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--timeout", type=float, default=180.0)
    p.add_argument("--stream", action="store_true", help="Measure TTFT via SSE.")
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument(
        "--thinking-only",
        action="store_true",
        help="Only run thinking mode.",
    )
    p.add_argument(
        "--non-thinking-only",
        action="store_true",
        help="Only run non-thinking mode.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    base = args.base_url.rstrip("/")
    url = f"{base}/chat/completions"

    api_key = args.api_key or load_dotenv_key(
        "OPENROUTER_API_KEY",
        "GROQ_API_KEY",
        "OPENAI_API_KEY",
        "MODELSCOPE_API_KEY",
        "API_KEY",
    )
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    print("Qwen / hybrid reasoning latency bench")
    print(f"  url      {url}")
    print(f"  model    {args.model}")
    print(f"  method   {args.method}")
    print(f"  stream   {args.stream}")
    print(f"  runs     {args.runs} (+{args.warmup} warmup) per mode")
    if "127.0.0.1:1338" in base or "localhost:1338" in base:
        if args.method in ("body", "both"):
            print(
                "  NOTE: local proxy may strip enable_thinking / chat_template_kwargs.\n"
                "        Prefer --method prompt against :1338, or --base-url to a real provider."
            )

    modes: list[tuple[str, bool]] = []
    if not args.non_thinking_only:
        modes.append(("thinking", True))
    if not args.thinking_only:
        modes.append(("non_thinking", False))

    runner = run_once_stream if args.stream else run_once_sync
    results: dict[str, list[Trial]] = {m: [] for m, _ in modes}

    with httpx.Client() as client:
        for mode_name, thinking in modes:
            for i in range(args.warmup + args.runs):
                payload = build_payload(
                    model=args.model,
                    prompt=args.prompt,
                    thinking=thinking,
                    method=args.method,
                    max_tokens=args.max_tokens,
                    stream=args.stream,
                    effort_on=args.effort_on,
                    effort_off=args.effort_off,
                )
                trial = runner(client, url, headers, payload, mode_name, args.method, args.timeout)
                tag = "warmup" if i < args.warmup else f"run {i - args.warmup + 1}"
                status = "OK" if trial.ok else "FAIL"
                print(
                    f"[{mode_name:13}] {tag:8} {status:4}  "
                    f"{trial.total_ms:8.1f} ms  "
                    f"ttft={trial.ttft_ms or 0:7.1f}  "
                    f"r_chars={trial.reasoning_chars:5d}  "
                    f"{(trial.error or trial.content_preview)[:70]}"
                )
                if i >= args.warmup:
                    results[mode_name].append(trial)

    for mode_name, _ in modes:
        summarize(mode_name, results[mode_name])

    if "thinking" in results and "non_thinking" in results:
        compare(results["thinking"], results["non_thinking"])

    # Exit non-zero if either side all failed
    for trials in results.values():
        if trials and not any(t.ok for t in trials):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
