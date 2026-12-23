import asyncio
import os

import httpx

URL = "https://api.llm7.io/v1/chat/completions"
MODELS = ["mistral-small-3.2", "GLM-4.6V-Flash"]


def load_key() -> str | None:
    if os.path.exists(".env"):
        for line in open(".env", encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                if k.strip() == "LLM7_API_KEY":
                    return v.strip().strip('"').strip("'")
    return os.environ.get("LLM7_API_KEY")


async def probe(model: str, key: str | None) -> None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Say OK only."}],
        "max_tokens": 10,
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    async with httpx.AsyncClient() as c:
        r = await c.post(URL, json=payload, headers=headers, timeout=20)

    if r.status_code == 200:
        txt = r.json().get("choices", [{}])[0].get("message", {}).get("content", "").strip()[:60]
        print(f"[PASS] [200]  {model:25} | {txt!r}")
    else:
        try:
            msg = r.json().get("error", {}).get("message", "") or r.json().get("detail", "")
        except Exception:
            msg = r.text[:120]
        print(f"[FAIL] [{r.status_code}]  {model:25} | {msg}")


async def main() -> None:
    key = load_key()
    suffix = f"{key[:8]}...{key[-4:]}" if key else "NONE"
    print("--- LLM7 Targeted Probe (2 untested models) ---")
    print(f"Key: {suffix}\n")
    for m in MODELS:
        await probe(m, key)
        await asyncio.sleep(2)
    print("\n--- Done ---")


asyncio.run(main())
