import yaml

with open("config/providers.yaml") as f:
    config = yaml.safe_load(f)

configured = list(config.get("providers", {}).keys())
configured_lower = [p.lower() for p in configured]

# All permanent free-tier providers from the list
free_list = [
    "Groq",
    "Google AI Studio (GeminiPro)",
    "Mistral AI",
    "Cerebras",
    "Zhipu AI",
    "GitHub Models",
    "Cohere",
    "Cloudflare",
    "OpenRouter",
    "Hugging Face",
    "NVIDIA NIM",
    "Kilo Code",
    "SiliconFlow",
    "OVHcloud",
    "LLM7.io",
    "Aion Labs",
    "ModelScope",
    "Ollama Cloud",
]

print("=== Configured providers in config/providers.yaml ===")
for p in configured:
    print(f"  {p}")

print()
print("=== Free-tier providers NOT in config ===")
not_found = []
for p in free_list:
    pl = p.lower()
    found = False
    for c in configured_lower:
        # Direct match
        if c == pl.split("(")[0].strip():
            found = True
            break
        # GeminiPro / Gemini family
        if "gemini" in pl and "gemini" in c:
            found = True
            break
        # Mistral
        if "mistral" in pl and "mistral" in c:
            found = True
            break
        # GitHub
        if "github" in pl and "github" in c:
            found = True
            break
        # NVIDIA
        if "nvidia" in pl and "nvidia" in c:
            found = True
            break
        # OpenRouter
        if "openrouter" in pl and "openrouter" in c:
            found = True
            break
    if not found:
        not_found.append(p)
        print(f"  {p}")

print()
print("=== URLs of missing providers ===")
urls = {
    "Zhipu AI": "https://open.bigmodel.cn/ (API endpoint: open.bigmodel.cn/api/paas/v4)",
    "Cohere": "https://api.cohere.com/ (API endpoint: api.cohere.com/v2)",
    "Cloudflare": "https://api.cloudflare.com/ (Workers AI endpoint: api.cloudflare.com/client/v4/accounts/{id}/ai/run)",
    "Hugging Face": "https://huggingface.co/ (API endpoint: router.huggingface.co/v1)",
    "Kilo Code": "https://kilo.ai/ (API endpoint: api.kilo.ai/api/gateway)",
    "SiliconFlow": "https://siliconflow.cn/ (API endpoint: api.siliconflow.cn/v1)",
    "OVHcloud": "https://kepler.endpoints.ovh.ai/ (API endpoint: oai.endpoints.kepler.ai.cloud.ovh.net/v1 - no API key needed)",
    "LLM7.io": "https://llm7.io/ (API endpoint: api.llm7.io/v1 - no registration)",
    "Aion Labs": "https://aionlabs.ai/ (API endpoint: api.aionlabs.ai/v1)",
    "ModelScope": "https://modelscope.cn/ (API endpoint: api-inference.modelscope.cn/v1)",
    "Ollama Cloud": "https://ollama.com/ (API endpoint: api.ollama.com - uses Ollama API, NOT OpenAI SDK compatible)",
}
for p in not_found:
    print(f"  * {p}")
    print(f"      URL: {urls.get(p, 'N/A')}")
