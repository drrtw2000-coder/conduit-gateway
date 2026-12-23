import asyncio
import os

import httpx

# CORRECT DOMAIN: ModelScope's API-Inference service is .ai, not .cn.
# The .cn endpoint rejects every token with 401 Authentication failed.
MODELSCOPE_URL = "https://api-inference.modelscope.ai/v1/chat/completions"
MODELS_URL = "https://api-inference.modelscope.ai/v1/models"

# VERIFIED MODEL IDs from the /v1/models endpoint on the .ai domain.
MODELS_TO_TEST = [
    "zai-org/GLM-4.7-Flash",
    "zai-org/GLM-5.2",
    "deepseek-ai/DeepSeek-V4-Pro",
    "Qwen/Qwen3-235B-A22B-Instruct-2507",
    "stepfun-ai/Step-3.5-Flash",
]


def load_env_key():
    """Simple .env parser to grab MODELSCOPE_API_KEY"""
    env_path = ".env"
    key = None
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    if k.strip() == "MODELSCOPE_API_KEY":
                        key = v.strip().strip('"').strip("'")
                        break
    if key is None:
        key = os.environ.get("MODELSCOPE_API_KEY")

    # The .ai endpoint accepts both the "ms-" prefixed and bare key formats.
    # Keep the key as-is from .env (already stored without the prefix).
    return key


async def test_model(client: httpx.AsyncClient, model: str, api_key: str | None, label: str):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Say 'OK' and nothing else."}],
        "max_tokens": 10,
        "stream": False,
    }

    headers = {
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Conduit-Probe/2.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        resp = await client.post(MODELSCOPE_URL, json=payload, headers=headers)

        if resp.status_code == 200:
            data = resp.json()
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            print(
                f"[200 OK]   {label:12} | {model:40} | ACCESS GRANTED. Response: {content[:50].strip()}"
            )
        else:
            try:
                err_data = resp.json()
                err_msg = (
                    err_data.get("error", {}).get("message", "")
                    or err_data.get("detail", "")
                    or err_data.get("message", "")
                    or str(err_data)
                )
            except Exception:
                err_msg = resp.text[:150]
            print(f"[{resp.status_code} FAIL]  {label:12} | {model:40} | REJECTED: {err_msg}")

    except Exception as e:
        print(f"[ERR]      {label:12} | {model:40} | Network/Timeout Error: {e}")


async def list_models(client: httpx.AsyncClient, api_key: str | None, label: str):
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Conduit-Probe/2.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        resp = await client.get(MODELS_URL, headers=headers)
        if resp.status_code == 200:
            data = resp.json()
            models = [
                m.get("id") for m in data.get("data", []) if isinstance(m, dict) and "id" in m
            ]
            print(f"\n[{label}] Discovered {len(models)} models via /v1/models endpoint.")
            for m in models[:10]:
                print(f"  - {m}")
            if len(models) > 10:
                print(f"  ... and {len(models) - 10} more.")
        else:
            print(f"\n[{label}] /v1/models returned {resp.status_code}: {resp.text[:100]}")
    except Exception as e:
        print(f"\n[{label}] /v1/models failed: {e}")


async def main():
    api_key = load_env_key()

    print("--- Testing ModelScope API (api-inference.modelscope.ai) ---\n")

    # Enable HTTP/2 and increase timeout for cold-starts on massive models (like Qwen3-235B)
    limits = httpx.Limits(max_connections=10, max_keepalive_connections=5)
    async with httpx.AsyncClient(http2=True, limits=limits, timeout=30.0) as client:
        print("=== Phase 1: Model Discovery (/v1/models) ===")
        await list_models(client, None, "Anon")
        if api_key:
            await list_models(client, api_key, "Auth")
        else:
            print("\n[Auth] No MODELSCOPE_API_KEY found in .env. Skipping authenticated discovery.")

        print("\n=== Phase 2: Chat Completions Probe ===")
        print("\n--- Anonymous Access ---")
        for model in MODELS_TO_TEST:
            await test_model(client, model, None, "Anon")
            await asyncio.sleep(1)

        if api_key:
            # Safely slice the key for logging
            safe_key = f"{api_key[:8]}...{api_key[-4:]}" if len(api_key) > 12 else "***"
            print(f"\n--- Authenticated Access (Key: {safe_key}) ---")
            for model in MODELS_TO_TEST:
                await test_model(client, model, api_key, "Auth")
                await asyncio.sleep(1)
        else:
            print("\n--- Authenticated Access Skipped (No Key) ---")


if __name__ == "__main__":
    asyncio.run(main())
