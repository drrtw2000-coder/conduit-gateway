"""
Authenticated LLM7 probe — uses LLM7_API_KEY from .env.
Tests premium models that failed anonymously to determine
whether failures are auth-tier vs empty-wallet issues.
"""

import asyncio
import os

import httpx

LLM7_URL = "https://api.llm7.io/v1/chat/completions"

MODELS_TO_TEST = [
    # Premium models that failed anonymously
    "claude-sonnet-4-6",
    "gpt-5.5",
    "gpt-5.4",
    "deepseek-v4-flash",
    "glm-5",
    "kimi-k2.6",
    "minimax-m2.7",
    # Confirmed-free baselines (should always 200)
    "qwen3-235b",
    "codestral-latest",
]


def load_env_key() -> str | None:
    """Minimal .env parser — no dependency on python-dotenv."""
    env_path = ".env"
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, _, v = line.partition("=")
                    if k.strip() == "LLM7_API_KEY":
                        return v.strip().strip('"').strip("'")
    return os.environ.get("LLM7_API_KEY")


async def probe(client: httpx.AsyncClient, model: str, api_key: str) -> None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Say 'OK' and nothing else."}],
        "max_tokens": 10,
        "stream": False,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    try:
        resp = await client.post(LLM7_URL, json=payload, headers=headers, timeout=20.0)
        if resp.status_code == 200:
            data = resp.json()
            content = (
                data.get("choices", [{}])[0].get("message", {}).get("content", "").strip()[:60]
            )
            print(f"[PASS] [200]   {model:30} | GRANTED  -> {content!r}")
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
            print(f"[FAIL] [{resp.status_code}]   {model:30} | {msg}")
    except Exception as exc:
        print(f"[ERR]  [NET]   {model:30} | {exc}")


async def main() -> None:
    api_key = load_env_key()
    if not api_key:
        print("FATAL: LLM7_API_KEY not found in .env or environment.")
        return

    print("--- LLM7 Authenticated Probe ---")
    print(f"Key     : {api_key[:8]}...{api_key[-4:]}")
    print(f"Endpoint: {LLM7_URL}")
    print(f"Models  : {len(MODELS_TO_TEST)}\n")

    async with httpx.AsyncClient() as client:
        for model in MODELS_TO_TEST:
            await probe(client, model, api_key)
            await asyncio.sleep(2)  # stay under 1-concurrent limit

    print("\n--- Done ---")


if __name__ == "__main__":
    asyncio.run(main())
