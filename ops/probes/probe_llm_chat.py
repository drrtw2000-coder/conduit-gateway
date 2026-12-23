import asyncio

import httpx
import pytest


def _gateway_reachable() -> bool:
    try:
        with httpx.Client(timeout=2.0) as c:
            return c.get("http://127.0.0.1:1338/healthz").status_code == 200
    except Exception:
        return False


async def test_chat_completion():
    if not _gateway_reachable():
        pytest.skip("gateway not running at http://127.0.0.1:1338")

    url = "http://127.0.0.1:1338/v1/chat/completions"
    payload = {
        "model": "gateway-turbo",
        "messages": [{"role": "user", "content": "Say OK only."}],
        "max_tokens": 10,
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}

    async with httpx.AsyncClient() as c:
        r = await c.post(url, json=payload, headers=headers, timeout=30)

    print(f"Status : {r.status_code}")
    if r.status_code == 200:
        txt = r.json().get("choices", [{}])[0].get("message", {}).get("content", "").strip()
        print(f"Reply  : {txt!r}")
    else:
        print(f"Body   : {r.text[:300]}")


async def test_stream():
    if not _gateway_reachable():
        pytest.skip("gateway not running at http://127.0.0.1:1338")

    url = "http://127.0.0.1:1338/v1/chat/completions"
    payload = {
        "model": "gateway-turbo",
        "messages": [{"role": "user", "content": "Say Hi only."}],
        "max_tokens": 20,
        "stream": True,
    }
    headers = {"Content-Type": "application/json"}

    chunks = []
    async with httpx.AsyncClient() as c:
        async with c.stream("POST", url, json=payload, headers=headers, timeout=30) as r:
            print(f"Status : {r.status_code}")
            async for line in r.aiter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data = line[6:].strip()
                if data == "[DONE]":
                    break
                chunks.append(data)

    print(f"Chunks : {len(chunks)}")
    print(f"Body   : {chunks}")


async def main():
    print("=== Non-streaming ===")
    await test_chat_completion()
    print()
    print("=== Streaming ===")
    await test_stream()


if __name__ == "__main__":
    asyncio.run(main())
