import argparse
import asyncio

import httpx

GATEWAY_URL = "http://127.0.0.1:1338/v1/chat/completions"
MODELSCOPE_URL = "https://api-inference.modelscope.ai/v1/chat/completions"

# <-- Paste the model you want to check here (or pass it as a CLI arg) -->
DEFAULT_MODEL = "ModelScope/Qwen/Qwen3.8—27B"

PROMPT = "Say 'OK' and nothing else."
MAX_TOKENS = 32


async def check_non_stream(url: str, model: str, headers: dict, timeout: float) -> None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": MAX_TOKENS,
        "stream": False,
    }
    async with httpx.AsyncClient(timeout=timeout) as c:
        try:
            r = await c.post(url, json=payload, headers=headers)
        except Exception as e:
            print(f"  [non-stream] NETWORK ERROR: {e}")
            return
        if r.status_code == 200:
            txt = r.json().get("choices", [{}])[0].get("message", {}).get("content", "").strip()
            print(f"  [non-stream] 200 OK -> {txt!r}")
        else:
            print(f"  [non-stream] {r.status_code} -> {r.text[:300]}")


async def check_stream(url: str, model: str, headers: dict, timeout: float) -> None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": MAX_TOKENS,
        "stream": True,
    }
    chunks = []
    async with httpx.AsyncClient(timeout=timeout) as c:
        try:
            async with c.stream("POST", url, json=payload, headers=headers) as r:
                if r.status_code != 200:
                    body = await r.aread()
                    print(f"  [stream] {r.status_code} -> {body[:300]!r}")
                    return
                async for line in r.aiter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    if data == "[DONE]":
                        break
                    chunks.append(data)
        except Exception as e:
            print(f"  [stream] NETWORK ERROR: {e}")
            return
    print(f"  [stream] {len(chunks)} chunks -> {chunks[:3]}")


def modelscope_headers() -> dict:
    import os

    key = os.environ.get("MODELSCOPE_API_KEY")
    h = {
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Conduit-Probe/2.0",
    }
    if key:
        h["Authorization"] = f"Bearer {key}"
    return h


async def main() -> None:
    ap = argparse.ArgumentParser(description="Paste a model and check if it works.")
    ap.add_argument("model", nargs="?", default=DEFAULT_MODEL, help="Model id to test")
    ap.add_argument("--target", choices=["gateway", "modelscope"], default="gateway")
    ap.add_argument("--timeout", type=float, default=30.0)
    args = ap.parse_args()

    model = args.model
    print(f"Checking model: {model!r} via {args.target}")

    if args.target == "gateway":
        url = GATEWAY_URL
        headers = {"Content-Type": "application/json"}
    else:
        url = MODELSCOPE_URL
        headers = modelscope_headers()

    await check_non_stream(url, model, headers, args.timeout)
    await check_stream(url, model, headers, args.timeout)


if __name__ == "__main__":
    asyncio.run(main())
