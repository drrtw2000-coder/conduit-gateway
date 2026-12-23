import argparse
import asyncio
import statistics
import time
from collections import Counter
from dataclasses import dataclass

import httpx


@dataclass
class RequestResult:
    success: bool = False
    status_code: int = 0
    ttft_s: float = 0.0
    total_s: float = 0.0
    token_count: int = 0
    error_type: str = ""
    error_detail: str = ""


async def stream_request(
    client: httpx.AsyncClient, url: str, headers: dict, payload: dict
) -> RequestResult:
    result = RequestResult()
    start_time = time.monotonic()
    first_token_time = 0.0
    tokens = 0

    try:
        async with client.stream(
            "POST", url, headers=headers, json=payload, timeout=120.0
        ) as response:
            result.status_code = response.status_code
            if response.status_code >= 400:
                body = await response.aread()
                result.error_detail = body.decode("utf-8", errors="ignore")[:200]
                if response.status_code == 429:
                    result.error_type = "rate_limited"
                elif response.status_code >= 500:
                    result.error_type = "gateway_error"
                else:
                    result.error_type = "client_error"
                return result

            async for line in response.aiter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                tokens += 1
                if first_token_time == 0.0:
                    first_token_time = time.monotonic() - start_time

        result.success = True
        result.token_count = tokens

    except httpx.RequestError as exc:
        result.error_type = type(exc).__name__
        result.error_detail = str(exc)[:200]
    except Exception as exc:
        result.error_type = "unexpected_exception"
        result.error_detail = str(exc)[:200]
    finally:
        result.ttft_s = first_token_time if first_token_time > 0 else 0.0
        result.total_s = time.monotonic() - start_time

    return result


async def worker(
    client: httpx.AsyncClient,
    url: str,
    headers: dict,
    payload: dict,
    results: list,
    idx: int,
) -> None:
    await asyncio.sleep(0.001 * (idx % 10))
    res = await stream_request(client, url, headers, payload)
    results[idx] = res
    mark = "[OK]" if res.success else "[XX]"
    print(
        f"  {mark} [{idx + 1:04d}] HTTP {res.status_code} | "
        f"TTFT {res.ttft_s:.3f}s | Total {res.total_s:.3f}s | "
        f"Chunks {res.token_count}" + (f" | ERR: {res.error_type}" if not res.success else "")
    )


def percentile(data: list[float], p: float) -> float:
    if not data:
        return 0.0
    s = sorted(data)
    idx = int(len(s) * p / 100)
    return s[min(idx, len(s) - 1)]


def print_statistics(results: list, total_time: float) -> None:
    print("\n" + "=" * 65)
    print("  GATEWAY STRESS TEST SUMMARY")
    print("=" * 65)

    total = len(results)
    successes = [r for r in results if r.success]
    failures = [r for r in results if not r.success]
    success_pct = (len(successes) / total * 100) if total else 0.0

    print(f"  Total Requests   : {total}")
    print(f"  Successful       : {len(successes)}  ({success_pct:.1f}%)")
    print(f"  Failed           : {len(failures)}  ({100 - success_pct:.1f}%)")
    print(f"  Wall-Clock Time  : {total_time:.2f}s")
    print(f"  Throughput       : {total / total_time:.2f} req/s")

    if successes:
        ttfts = [r.ttft_s for r in successes if r.ttft_s > 0]
        totals = [r.total_s for r in successes]
        tokens = [r.token_count for r in successes]

        print("\n  LATENCY (successful streams)")
        print("  " + "-" * 63)
        if ttfts:
            print("  Time-to-First-Token (s):")
            print(
                f"    min={min(ttfts):.3f}  p50={percentile(ttfts, 50):.3f}"
                f"  p95={percentile(ttfts, 95):.3f}  p99={percentile(ttfts, 99):.3f}"
                f"  max={max(ttfts):.3f}"
            )
        print("  Total Stream Duration (s):")
        print(
            f"    min={min(totals):.3f}  p50={percentile(totals, 50):.3f}"
            f"  p95={percentile(totals, 95):.3f}  p99={percentile(totals, 99):.3f}"
            f"  max={max(totals):.3f}"
        )
        if tokens:
            print(
                f"  SSE Chunks — total={sum(tokens)}  "
                f"mean={statistics.mean(tokens):.1f}  max={max(tokens)}"
            )

    if failures:
        print("\n  ERROR BREAKDOWN")
        print("  " + "-" * 63)
        for err_type, count in Counter(r.error_type for r in failures).most_common():
            sample = next((r.error_detail for r in failures if r.error_type == err_type), "")
            print(f"  {err_type}: {count}x")
            if sample:
                print(f"    sample: {sample[:150]}")

    print("=" * 65 + "\n")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Gateway stress tester")
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:1338/v1/chat/completions",
        help="Gateway endpoint",
    )
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--total", type=int, default=50)
    parser.add_argument("--model", default="gateway-max")
    parser.add_argument(
        "--prompt",
        default="Write a 3 paragraph essay about the fall of the Roman Empire.",
    )
    args = parser.parse_args()

    headers = {"Content-Type": "application/json"}
    payload = {
        "model": args.model,
        "stream": True,
        "messages": [{"role": "user", "content": args.prompt}],
        "max_tokens": 500,
        "temperature": 0.7,
    }

    print("Gateway Stress Test")
    print(f"  Target      : {args.url}")
    print(f"  Model       : {args.model}")
    print(f"  Total reqs  : {args.total}")
    print(f"  Concurrency : {args.concurrency}")
    print(f"  Prompt      : {args.prompt[:60]}...")
    print()

    results: list[RequestResult] = [RequestResult() for _ in range(args.total)]
    limits = httpx.Limits(
        max_connections=args.concurrency,
        max_keepalive_connections=args.concurrency,
    )

    start_time = time.monotonic()
    async with httpx.AsyncClient(limits=limits, http2=False) as client:
        # Run in batches matching concurrency to avoid overwhelming the semaphore
        batch_size = args.concurrency
        for batch_start in range(0, args.total, batch_size):
            batch_end = min(batch_start + batch_size, args.total)
            batch = [
                worker(client, args.url, headers, payload, results, i)
                for i in range(batch_start, batch_end)
            ]
            await asyncio.gather(*batch)

    total_time = time.monotonic() - start_time
    print_statistics(results, total_time)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nAborted.")
