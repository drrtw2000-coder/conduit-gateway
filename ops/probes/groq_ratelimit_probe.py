"""
Groq rate-limit probe + stress test.

MODE 1 - single probe:
    python groq_ratelimit_probe.py gsk_xxx [--model MODEL] [--tokens N] [--prompt TEXT]
MODE 2 - depletion test (single key, sequential):
    python groq_ratelimit_probe.py --deplete gsk_xxx --n 5 [--model MODEL] [--tokens N]
MODE 3 - interleave test (per-key vs shared pool):
    python groq_ratelimit_probe.py --interleave gsk_keyA gsk_keyB --n 5 [--model MODEL]
MODE 4 - sweep test (per-model limits, one key, all models):
    python groq_ratelimit_probe.py --sweep gsk_xxx [--models m1,m2,m3]
MODE 5 - concurrent test (fires N requests at once, same key/model):
    python groq_ratelimit_probe.py --concurrent gsk_xxx --n 10 [--model MODEL]

Read the printed sequence, not just the last line.
"""

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

from kernel.clock import now_mono

URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "llama-3.1-8b-instant"

# Route table models — edit to match config/providers.yaml. Verify slugs
# against Groq's current model list before trusting a 400 as "doesn't exist"
# vs "deprecated" vs "wrong name".
DEFAULT_MODELS = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "llama-4-scout-17b-16e-instruct",
    "gpt-oss-120b",
    "gpt-oss-20b",
    "deepseek-r1-distill-llama-70b",
    "qwen-qwq-32b",
    "mixtral-8x7b-32768",
]

RATE_HEADERS = [
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-reset-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-tokens",
    "retry-after",
]


def call(
    api_key: str, model: str = DEFAULT_MODEL, max_tokens: int = 1, prompt: str = "hi"
) -> requests.Response:
    return requests.post(
        URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
        },
        timeout=30,
    )


def short(k: str) -> str:
    return k[:12] + "..."


def row(label: str, resp: requests.Response) -> None:
    h = resp.headers
    print(
        f"{label:<20} status={resp.status_code:<4} "
        f"req_remaining={h.get('x-ratelimit-remaining-requests', '?'):<8} "
        f"req_limit={h.get('x-ratelimit-limit-requests', '?'):<8} "
        f"tok_remaining={h.get('x-ratelimit-remaining-tokens', '?'):<8} "
        f"tok_limit={h.get('x-ratelimit-limit-tokens', '?'):<8} "
        f"reset_req={h.get('x-ratelimit-reset-requests', '?'):<8} "
        f"reset_tok={h.get('x-ratelimit-reset-tokens', '?')}"
    )


def single_probe(api_key: str, model: str, max_tokens: int, prompt: str) -> None:
    resp = call(api_key, model, max_tokens, prompt)
    print(f"model: {model}  status: {resp.status_code}")
    for h in RATE_HEADERS:
        if h in resp.headers:
            print(f"{h}: {resp.headers[h]}")
    if resp.status_code >= 400:
        print("\nresponse body:", resp.text[:500])


def deplete_test(api_key: str, n: int, model: str, max_tokens: int, prompt: str) -> None:
    print(f"depletion test: {n} calls on {short(api_key)} model={model} max_tokens={max_tokens}\n")
    for i in range(n):
        resp = call(api_key, model, max_tokens, prompt)
        row(f"call {i + 1}", resp)
        time.sleep(0.3)


def interleave_test(key_a: str, key_b: str, n: int, model: str) -> None:
    print(f"interleave test: {n} rounds, A={short(key_a)} B={short(key_b)} model={model}\n")
    for i in range(n):
        row(f"round {i + 1} A", call(key_a, model))
        row(f"round {i + 1} B", call(key_b, model))
        time.sleep(0.3)


def sweep_test(api_key: str, models: list[str]) -> None:
    # One call per model, same key. Reveals per-model rpm/tpm/rpd — the
    # thing you don't have yet for anything but llama-3.1-8b-instant.
    print(f"sweep test: {len(models)} models on {short(api_key)}\n")
    for m in models:
        try:
            resp = call(api_key, model=m)
            row(m, resp)
        except requests.RequestException as e:
            print(f"{m:<20} ERROR {e}")
        time.sleep(0.5)


def concurrent_test(api_key: str, n: int, model: str) -> None:
    # Fires N requests at once via threads, same key+model. If Groq enforces
    # a concurrency ceiling distinct from rpm/tpm/rpd, you'll see 429s here
    # that sequential depletion wouldn't produce at this request count.
    print(f"concurrent test: {n} simultaneous calls on {short(api_key)} model={model}\n")
    start = now_mono()
    with ThreadPoolExecutor(max_workers=n) as ex:
        futures = {ex.submit(call, api_key, model): i for i in range(n)}
        for fut in as_completed(futures):
            i = futures[fut]
            t = now_mono() - start
            try:
                resp = fut.result()
                row(f"req {i + 1} (t={t:.2f}s)", resp)
            except requests.RequestException as e:
                print(f"req {i + 1} (t={t:.2f}s) ERROR {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deplete", metavar="KEY")
    parser.add_argument("--interleave", metavar="KEY", nargs=2)
    parser.add_argument("--sweep", metavar="KEY")
    parser.add_argument("--concurrent", metavar="KEY")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--models", default=",".join(DEFAULT_MODELS), help="comma-separated list for --sweep"
    )
    parser.add_argument(
        "--tokens", type=int, default=1, help="max_tokens; use >1 to get a real tpm reading"
    )
    parser.add_argument("--prompt", default="hi")
    parser.add_argument("key", nargs="?")
    args = parser.parse_args()

    if args.deplete:
        deplete_test(args.deplete, args.n, args.model, args.tokens, args.prompt)
    elif args.interleave:
        interleave_test(args.interleave[0], args.interleave[1], args.n, args.model)
    elif args.sweep:
        sweep_test(args.sweep, args.models.split(","))
    elif args.concurrent:
        concurrent_test(args.concurrent, args.n, args.model)
    else:
        api_key = args.key or os.environ.get("GROQ_API_KEY")
        if not api_key:
            print("No API key provided. Set GROQ_API_KEY or pass as first arg.")
            sys.exit(1)
        single_probe(api_key, args.model, args.tokens, args.prompt)


if __name__ == "__main__":
    main()
