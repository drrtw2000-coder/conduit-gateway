#!/usr/bin/env python3
"""
Antigravity / Conduit Gateway Benchmark Tool
--------------------------------------------
An isolated, async benchmarking script to measure TTFT, End-to-End Latency,
Throughput (req/s), and Tokens/s against the local gateway.

Usage:
    python benchmark.py --requests 100 --concurrency 10 --stream
    python benchmark.py --requests 50 --concurrency 5 --model "anthropic/claude-3-haiku-20240307"
"""

import argparse
import asyncio
import json
import sys
import time
from dataclasses import dataclass
from typing import List, Optional

import httpx


@dataclass
class RequestResult:
    success: bool
    ttft_ms: Optional[float] = None
    total_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    chunks: int = 0
    error: str = ""
    response_text: str = ""
    route: str = ""

    @property
    def tps(self) -> float:
        """Tokens per second (based on completion tokens or chunks)"""
        if self.total_ms <= 0:
            return 0.0
        tokens = self.completion_tokens if self.completion_tokens > 0 else self.chunks
        return tokens / (self.total_ms / 1000.0)


def percentile(data: List[float], p: float) -> float:
    if not data:
        return 0.0
    k = (len(data) - 1) * (p / 100.0)
    f = int(k)
    c = f + 1
    if c >= len(data):
        return data[f]
    return data[f] + (k - f) * (data[c] - data[f])


async def run_request(
    client: httpx.AsyncClient,
    url: str,
    headers: dict,
    payload: dict,
    stream: bool,
    semaphore: asyncio.Semaphore,
) -> RequestResult:
    async with semaphore:
        start_time = time.perf_counter()
        ttft = None
        chunks = 0
        prompt_tokens = 0
        completion_tokens = 0
        accumulated_text = []
        served_route = ""

        try:
            if stream:
                async with client.stream(
                    "POST", url, json=payload, headers=headers, timeout=120.0
                ) as response:
                    if response.status_code >= 400:
                        body = await response.aread()
                        return RequestResult(
                            success=False,
                            total_ms=(time.perf_counter() - start_time) * 1000,
                            error=f"HTTP {response.status_code}: {body.decode('utf-8', errors='ignore')[:100]}",
                        )

                    async for line in response.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        data_str = line[6:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        # Check for usage in the final chunk (OpenAI standard)
                        if data.get("usage"):
                            prompt_tokens = data["usage"].get("prompt_tokens", 0)
                            completion_tokens = data["usage"].get("completion_tokens", 0)

                        # Capture served route from model field
                        if not served_route and data.get("model"):
                            served_route = data["model"]

                        choices = data.get("choices", [])
                        if choices:
                            delta = choices[0].get("delta", {})
                            content = delta.get("content", "")
                            if content:
                                accumulated_text.append(content)
                                if ttft is None:
                                    ttft = (time.perf_counter() - start_time) * 1000
                                chunks += 1

            else:
                response = await client.post(url, json=payload, headers=headers, timeout=120.0)
                if response.status_code >= 400:
                    return RequestResult(
                        success=False,
                        total_ms=(time.perf_counter() - start_time) * 1000,
                        error=f"HTTP {response.status_code}: {response.text[:100]}",
                    )
                data = response.json()
                usage = data.get("usage", {})
                prompt_tokens = usage.get("prompt_tokens", 0)
                completion_tokens = usage.get("completion_tokens", 0)
                ttft = (time.perf_counter() - start_time) * 1000  # For non-stream, TTFT == Total
                chunks = completion_tokens
                served_route = data.get("model", "")
                # Extract response content
                choices = data.get("choices", [])
                if choices:
                    msg = choices[0].get("message", {})
                    accumulated_text.append(msg.get("content", ""))

            end_time = time.perf_counter()
            total_ms = (end_time - start_time) * 1000

            return RequestResult(
                success=True,
                ttft_ms=ttft,
                total_ms=total_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                chunks=chunks,
                response_text="".join(accumulated_text),
                route=served_route,
            )

        except Exception as e:
            end_time = time.perf_counter()
            return RequestResult(
                success=False,
                total_ms=(end_time - start_time) * 1000,
                error=f"{type(e).__name__}: {e!s}",
            )


def print_report(results: List[RequestResult], total_duration_s: float, stream: bool):
    successful = [r for r in results if r.success]
    failed = [r for r in results if not r.success]

    print("\n" + "=" * 65)
    print("  ANTIGRAVITY GATEWAY BENCHMARK REPORT")
    print("=" * 65)
    print(f"  Total Requests:   {len(results)}")
    print(f"  Successful:       {len(successful)} ({100 * len(successful) / len(results):.1f}%)")
    print(f"  Failed:           {len(failed)}")
    print(f"  Total Duration:   {total_duration_s:.2f}s")
    if total_duration_s > 0:
        print(f"  Throughput:       {len(successful) / total_duration_s:.2f} req/s")

    if not successful:
        print("\n  [!] No successful requests. Cannot calculate latency metrics.")
        if failed:
            print(f"\n  Sample Error: {failed[0].error}")
        return

    ttfts = sorted([r.ttft_ms for r in successful if r.ttft_ms is not None])
    latencies = sorted([r.total_ms for r in successful])
    tps_list = sorted([r.tps for r in successful if r.tps > 0])

    total_prompt_tokens = sum(r.prompt_tokens for r in successful)
    total_comp_tokens = sum(
        r.completion_tokens if r.completion_tokens > 0 else r.chunks for r in successful
    )

    print("\n  LATENCY METRICS (ms)")
    print("-" * 65)
    if stream and ttfts:
        print("  Time to First Token (TTFT):")
        print(
            f"    Min: {min(ttfts):8.2f}   P50: {percentile(ttfts, 50):8.2f}   P95: {percentile(ttfts, 95):8.2f}   P99: {percentile(ttfts, 99):8.2f}"
        )

    print("  End-to-End Latency:")
    print(
        f"    Min: {min(latencies):8.2f}   P50: {percentile(latencies, 50):8.2f}   P95: {percentile(latencies, 95):8.2f}   P99: {percentile(latencies, 99):8.2f}"
    )

    if tps_list:
        print("\n  THROUGHPUT METRICS")
        print("-" * 65)
        print("  Tokens / Second (per request):")
        print(
            f"    Min: {min(tps_list):8.2f}   P50: {percentile(tps_list, 50):8.2f}   P95: {percentile(tps_list, 95):8.2f}   Max: {max(tps_list):8.2f}"
        )

    print("\n  TOKEN USAGE")
    print("-" * 65)
    print(f"  Total Prompt Tokens:     {total_prompt_tokens}")
    print(f"  Total Completion Tokens: {total_comp_tokens}")

    if failed:
        print("\n  ERRORS")
        print("-" * 65)
        error_counts = {}
        for r in failed:
            error_counts[r.error] = error_counts.get(r.error, 0) + 1
        for err, count in sorted(error_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"  [{count}x] {err}")

    # Show prompt and responses
    if successful:
        print("\n  RESPONSES")
        print("-" * 65)
        for idx, r in enumerate(successful, 1):
            route_tag = f" [{r.route}]" if r.route else ""
            preview = r.response_text[:300]
            if len(r.response_text) > 300:
                preview += "..."
            print(f"  #{idx}{route_tag} ({r.total_ms / 1000:.2f}s):")
            for line in preview.split("\n"):
                print(f"    {line}")
            print()

    print("=" * 65 + "\n")


async def main():
    parser = argparse.ArgumentParser(description="Benchmark Antigravity Gateway")
    parser.add_argument(
        "--url",
        type=str,
        default="http://127.0.0.1:1338/v1/chat/completions",
        help="Gateway endpoint",
    )
    parser.add_argument(
        "--model", type=str, default="openai/gpt-4o-mini", help="Target model (provider/model)"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Write a detailed 3-paragraph essay about the architecture of modern AI gateways.",
        help="Prompt to send",
    )
    parser.add_argument("--requests", type=int, default=20, help="Total number of requests to send")
    parser.add_argument("--concurrency", type=int, default=5, help="Maximum concurrent requests")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max tokens to generate")
    parser.add_argument("--stream", action="store_true", help="Use streaming mode (measures TTFT)")
    parser.add_argument("--api-key", type=str, default="", help="Bearer token for authentication")
    parser.add_argument(
        "--provider",
        type=str,
        help="Optional: Force specific provider via X-Conduit-Provider header",
    )

    args = parser.parse_args()

    # Extract provider and model if formatted as "provider/model"
    model_name = args.model
    headers = {"Content-Type": "application/json"}
    if "/" in args.model:
        prov, mod = args.model.split("/", 1)
        model_name = mod
        headers["X-Conduit-Provider"] = prov

    if args.provider:
        headers["X-Conduit-Provider"] = args.provider

    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": args.prompt}],
        "max_tokens": args.max_tokens,
        "stream": args.stream,
        "temperature": 0.7,
    }

    if args.stream:
        payload["stream_options"] = {"include_usage": True}

    print(f"\n[*] Benchmarking {args.url}")
    print(
        f"[*] Model: {args.model} | Requests: {args.requests} | Concurrency: {args.concurrency} | Stream: {args.stream}"
    )
    print(f"[*] Prompt: {args.prompt[:80]}{'...' if len(args.prompt) > 80 else ''}")

    semaphore = asyncio.Semaphore(args.concurrency)

    async with httpx.AsyncClient() as client:
        # Health check
        try:
            health_url = args.url.rsplit("/", 2)[0] + "/health"
            h = await client.get(health_url, timeout=5.0)
            if h.status_code != 200:
                print(f"[!] Gateway health check failed ({h.status_code}). Proceeding anyway...")
        except Exception as e:
            print(f"[!] Cannot reach gateway at {health_url}: {e}")
            sys.exit(1)

        GREEN = "\033[92m"
        RED = "\033[91m"
        RESET = "\033[0m"

        # Enable virtual terminal processing on Windows for ANSI colors
        if sys.platform == "win32":
            import os

            os.system("")

        start_time = time.perf_counter()
        tasks = [
            asyncio.create_task(
                run_request(client, args.url, headers, payload, args.stream, semaphore)
            )
            for _ in range(args.requests)
        ]

        results = []
        print(f"\n[*] Streaming results ({args.requests} requests total):", flush=True)
        for i, future in enumerate(asyncio.as_completed(tasks), 1):
            res = await future
            results.append(res)
            if res.success:
                ttft_str = (
                    f"TTFT: {res.ttft_ms / 1000.0:.2f}s" if res.ttft_ms is not None else "TTFT: N/A"
                )
                route_tag = f" [{res.route}]" if res.route else ""
                preview = res.response_text[:80].replace("\n", " ")
                if len(res.response_text) > 80:
                    preview += "..."
                print(
                    f"  {GREEN}[✓]{RESET} Request {i:3d}/{args.requests}{route_tag} in {res.total_ms / 1000.0:5.2f}s ({ttft_str}) | {res.tps:5.1f} tok/s",
                    flush=True,
                )
                if preview:
                    print(f"      {preview}", flush=True)
            else:
                print(
                    f"  {RED}[✗]{RESET} Request {i:3d}/{args.requests} failed: {res.error}",
                    flush=True,
                )

        total_duration = time.perf_counter() - start_time

    print_report(results, total_duration, args.stream)


if __name__ == "__main__":
    asyncio.run(main())
