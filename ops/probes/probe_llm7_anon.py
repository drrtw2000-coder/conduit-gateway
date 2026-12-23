"""
Sequential LLM7 probe — one request at a time to avoid the
'1 concurrent request' rate limit that masks auth results.
"""

import asyncio

import httpx

LLM7_URL = "https://api.llm7.io/v1/chat/completions"

MODELS_TO_TEST = [
    "claude-sonnet-4-6",
    "gpt-5.5",
    "codestral-latest",
    "devstral-small-2:24b",
    "qwen3-235b",
    "kimi-k2.6",
    "minimax-m2.7",
    "deepseek-v4-flash",
    "glm-5",
    "grok-3",
]

HEADERS = {"Content-Type": "application/json"}
PAYLOAD_TEMPLATE = {
    "messages": [{"role": "user", "content": "Say 'OK' and nothing else."}],
    "max_tokens": 10,
    "stream": False,
}


async def test_model(client: httpx.AsyncClient, model: str) -> None:
    payload = {**PAYLOAD_TEMPLATE, "model": model}
    try:
        resp = await client.post(LLM7_URL, json=payload, headers=HEADERS, timeout=20.0)
        if resp.status_code == 200:
            data = resp.json()
            content = (
                data.get("choices", [{}])[0].get("message", {}).get("content", "").strip()[:60]
            )
            print(f"[PASS] [200]   {model:28} | GRANTED  -> {content!r}")
        else:
            try:
                err = resp.json()
                msg = (
                    err.get("error", {}).get("message", "")
                    or err.get("detail", "")
                    or resp.text[:120]
                )
            except Exception:
                msg = resp.text[:120]
            print(f"[FAIL] [{resp.status_code}]   {model:28} | {msg}")
    except Exception as exc:
        print(f"[ERR]  [NET]   {model:28} | {exc}")


async def main() -> None:
    print("--- LLM7 Sequential Anonymous Probe ---")
    print(f"Endpoint : {LLM7_URL}")
    print("Auth     : NONE (no Authorization header)\n")

    async with httpx.AsyncClient() as client:
        for model in MODELS_TO_TEST:
            await test_model(client, model)
            await asyncio.sleep(2)  # stay well under the 1-concurrent limit

    print("\n--- Done ---")


if __name__ == "__main__":
    asyncio.run(main())
