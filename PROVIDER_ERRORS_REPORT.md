# Conduit Gateway — Provider Errors & Diagnostics Report

> **Generated:** 2026-08-20  
> **Log Sources Analyzed:** `server.log` (9.6 MB), live background server logs, and capability prober tasting traces.

---

## 1. Executive Summary & Provider Health Matrix

| Provider | Health Status | Failure Count | Primary Error Types | Root Cause Diagnosis |
| :--- | :--- | :--- | :--- | :--- |
| **DeepInfra** | 🔴 Inactive | 17 | `auth_invalid` | Placeholder API key (`your-deepinfra-key`) configured in `.env` |
| **Cerebras** | 🔴 Quota Exceeded | 102 | `payment_required`, `auth_exhausted` | Free quota consumed; requires paid billing |
| **DeepSeek** | 🔴 Zero Balance | 125 | `payment_required`, `auth_exhausted` | Account balance is $0.00 USD (`Insufficient Balance`) |
| **Friendli** | 🔴 Credits Exhausted | 143 | `payment_required`, `auth_exhausted` | Friendli Suite credits fully exhausted |
| **SambaNova** | 🔴 Billing Required | 67 | `payment_required`, `auth_exhausted` | Account requires payment method on SambaNova Cloud |
| **LLM7** | 🔴 Key Expired / Revoked | 325 | `auth_invalid`, `auth_exhausted`, `key_dead` | API key is invalid, expired, or revoked |
| **Ollama (Cloud)** | 🟡 Subscription Gated | 138 | `provider_blocked`, `auth_exhausted` | Models (e.g., `glm-5.2`) require paid Ollama Pro subscription |
| **ModelScope** | 🟡 Permission Gated | 283 | `provider_blocked`, `auth_exhausted` | Account lacks permission for restricted/private models |
| **Nvidia NIM** | 🟡 Deprecated Models | 818 | `model_gone` (404), `auth_exhausted` | Catalog contains retired/deleted Nvidia NIM function endpoints |
| **Groq** | 🟡 Model Not Found | 42 | `model_gone` (404) | Deprecated model requested (`llama-4-scout-17b-16e-instruct`) |
| **OpenRouter** | 🟡 Free-Tier Degraded | 474 | `empty_response`, `json_violated`, `rate_limited` | Upstream free community endpoints overloaded or returning 0 bytes |
| **Mistral** | 🟡 Timeouts & Exhaustion | 630 | `timeout`, `auth_exhausted`, `bad_request` | Upstream latency timeouts on preview/heavy models |
| **Kilo** | 🟢 Mostly Operational | 24 | `empty_response` | Intermittent 0-byte stream on free endpoints (`stepfun`, `nemotron`) |
| **GeminiPro** | 🟢 Healthy | 2 | `empty_response` | Highly reliable (37 models online; rare preview glitch) |
| **AionLabs** | 🟢 Healthy | 0 | None | 100% operational across all 4 models |
| **GitHub** | 🟢 Healthy | 0 | None | Operational |

---

## 2. Detailed Provider Diagnostics & Error Logs

---

### 🔴 1. DeepInfra
- **Status:** Inactive / Invalid Key
- **Logged Error Types:** `auth_invalid` (17 events)
- **Root Cause:** The `.env` file contains the placeholder key `DEEPINFRA_API_KEY=your-deepinfra-key`.
- **Sample Log Message:**
  ```json
  {"level":"ERROR","logger":"orchestration.executor","msg":"ADAPTER ERROR route=DeepInfra/meta-llama/Llama-3.3-70B-Instruct error=auth_invalid msg=auth_invalid: 401 Unauthorized"}
  ```
- **Remediation:**
  1. Generate a real API token from [deepinfra.com](https://deepinfra.com).
  2. Set `DEEPINFRA_API_KEY=<your_real_key>` in `.env` or leave empty to disable.

---

### 🔴 2. Cerebras
- **Status:** Payment Required / Quota Exhausted
- **Logged Error Types:** `payment_required` (11), `auth_exhausted` (44), `empty_response` (18)
- **Affected Routes:**
  - `Cerebras/gpt-oss-120b`
  - `Cerebras/llama-3.1-8b`
  - `Cerebras/llama-3.3-70b`
- **Sample Log Message:**
  ```json
  {"level":"WARNING","logger":"orchestration.executor","msg":"[taste-json_schema] ADAPTER ERROR route=Cerebras/gpt-oss-120b error=payment_required msg=payment_required: {\"message\":\"Payment required to access this resource. Visit your billing tab.\",\"type\":\"payment_required_error\",\"param\":\"quota\",\"code\":\"payment_required\"}"}
  {"level":"WARNING","logger":"orchestration.lifecycle","msg":"SERVE FAILED error=auth_exhausted detail=auth_exhausted: No usable keys available for provider Cerebras"}
  ```
- **Remediation:**
  1. Add a billing method or purchase credits at [cloud.cerebras.ai](https://cloud.cerebras.ai).
  2. Update `CEREBRAS_API_KEY` in `.env`.

---

### 🔴 3. DeepSeek
- **Status:** Insufficient Balance ($0.00 USD)
- **Logged Error Types:** `payment_required` (28), `auth_exhausted` (76), `key_dead` (1)
- **Affected Routes:**
  - `DeepSeek/deepseek-v4-pro`
  - `DeepSeek/deepseek-chat`
  - `DeepSeek/deepseek-reasoner`
- **Sample Log Message:**
  ```json
  {"level":"WARNING","logger":"orchestration.executor","msg":"[taste-json_schema] ADAPTER ERROR route=DeepSeek/deepseek-v4-pro error=payment_required msg=payment_required: {\"error\":{\"message\":\"Insufficient Balance\",\"type\":\"unknown_error\",\"param\":null,\"code\":\"invalid_request_error\"}} | upstream: Insufficient Balance"}
  ```
- **Remediation:**
  1. Top up account balance at [platform.deepseek.com](https://platform.deepseek.com).
  2. Update `DEEPSEEK_API_KEY` in `.env`.

---

### 🔴 4. Friendli
- **Status:** Credits Exhausted
- **Logged Error Types:** `payment_required` (111), `auth_exhausted` (25)
- **Affected Routes:**
  - `Friendli/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B`
  - `Friendli/meta-llama-3.1-70b-instruct`
  - `Friendli/mistral-large-2407`
- **Sample Log Message:**
  ```json
  {"level":"WARNING","logger":"orchestration.executor","msg":"[taste-json_schema] ADAPTER ERROR route=Friendli/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B error=payment_required msg=payment_required: {\"detail\":\"You've exhausted all your credits. Please purchase additional credits at https://friendli.ai/suite to continue.\"}"}
  ```
- **Remediation:**
  1. Replenish credits at [friendli.ai/suite](https://friendli.ai/suite).
  2. Update `FRIENDLI_API_KEY` in `.env`.

---

### 🔴 5. SambaNova
- **Status:** Payment Method Required
- **Logged Error Types:** `payment_required` (15), `auth_exhausted` (34), `rate_limited` (3)
- **Affected Routes:**
  - `SambaNova/Meta-Llama-3.3-70B-Instruct`
  - `SambaNova/Meta-Llama-3.1-405B-Instruct`
  - `SambaNova/Qwen2.5-Coder-32B-Instruct`
- **Sample Log Message:**
  ```json
  {"level":"WARNING","logger":"orchestration.executor","msg":"[taste-json_schema] ADAPTER ERROR route=SambaNova/Meta-Llama-3.3-70B-Instruct error=payment_required msg=payment_required: {\"error\":{\"balance_units\":0,\"billing_portal_url\":\"https://cloud.sambanova.ai/plans/billing\",\"code\":\"PAYMENT_METHOD_REQUIRED\",\"message\":\"A payment method is required. Add one at https://cloud.sambanova.ai/plans/billing to continue.\"}}"}
  ```
- **Remediation:**
  1. Add a payment method at [cloud.sambanova.ai/plans/billing](https://cloud.sambanova.ai/plans/billing).

---

### 🔴 6. LLM7
- **Status:** API Key Expired / Revoked
- **Logged Error Types:** `auth_invalid` (32), `auth_exhausted` (208), `key_dead` (4), `bad_request` (26)
- **Affected Routes:**
  - `LLM7/grok-4.6`
  - `LLM7/firefly-image-5`
  - `LLM7/claude-3-7-sonnet`
  - `LLM7/deepseek-v3`
- **Sample Log Message:**
  ```json
  {"level":"WARNING","logger":"orchestration.executor","msg":"[taste-json_schema] ADAPTER ERROR route=LLM7/grok-4.6 error=auth_invalid msg=auth_invalid: {\"error\":{\"message\":\"Your API key is invalid, expired, or revoked. Generate a new key at https://dash.llm7.io/#/api-keys\",\"type\":\"authentication_error\",\"param\":null,\"code\":\"invalid_api_key\"}}"}
  {"level":"ERROR","logger":"state.keys","msg":"KeyVault LLM7: key 0 -> DEAD (auth_invalid)"}
  ```
- **Remediation:**
  1. Generate a new API key at [dash.llm7.io/#/api-keys](https://dash.llm7.io/#/api-keys).
  2. Replace `LLM7_API_KEY` in `.env`.

---

### 🟡 7. Ollama (Cloud)
- **Status:** Subscription-Gated Models
- **Logged Error Types:** `provider_blocked` (12), `auth_exhausted` (100), `key_dead` (2)
- **Affected Routes:**
  - `Ollama/glm-5.2`
  - `Ollama/deepseek-v3`
- **Sample Log Message:**
  ```json
  {"level":"WARNING","logger":"orchestration.executor","msg":"[taste-json_schema] ADAPTER ERROR route=Ollama/glm-5.2 error=provider_blocked msg=provider_blocked: {\"error\":{\"message\":\"this model requires a subscription, upgrade for access: https://ollama.com/upgrade\",\"type\":\"api_error\",\"param\":null}}"}
  ```
- **Remediation:**
  1. Free tier accounts on Ollama Cloud cannot invoke gated models like `glm-5.2`.
  2. Use locally hosted Ollama instances or standard free models (`llama3.2`, `qwen2.5-coder`).

---

### 🟡 8. ModelScope
- **Status:** Account Permission Restrictions
- **Logged Error Types:** `provider_blocked` (5), `auth_exhausted` (225), `timeout` (2)
- **Affected Routes:**
  - `ModelScope/Qwen-Ambassador/Qwen3.7-Plus`
  - `ModelScope/ZhipuAI/glm-4-plus`
- **Sample Log Message:**
  ```json
  {"level":"WARNING","logger":"orchestration.executor","msg":"[taste-json_schema] ADAPTER ERROR route=ModelScope/Qwen-Ambassador/Qwen3.7-Plus error=provider_blocked msg=provider_blocked: {\"error\":{\"message\":\"your current account does not have access to this model\"}}"}
  ```
- **Remediation:**
  1. Apply for model access permission on ModelScope or route to unprivileged open models (e.g. `Qwen/Qwen2.5-7B-Instruct`).

---

### 🟡 9. Nvidia NIM
- **Status:** Deprecated Model IDs in Discovery
- **Logged Error Types:** `model_gone` (52), `auth_exhausted` (580), `timeout` (9)
- **Affected Routes (404 Upstream):**
  - `Nvidia/ibm/granite-3.0-3b-a800m-instruct` (`Function not found for account`)
  - `Nvidia/bigcode/starcoder2-15b` (`404 page not found`)
  - `Nvidia/meta/llama-3.2-1b-instruct`
- **Sample Log Message:**
  ```json
  {"level":"WARNING","logger":"orchestration.executor","msg":"[taste-json_schema] ADAPTER ERROR route=Nvidia/ibm/granite-3.0-3b-a800m-instruct error=model_gone msg=model_gone: {\"status\":404,\"title\":\"Not Found\",\"detail\":\"Function '67324577...': Not found for account\"}"}
  ```
- **Remediation:**
  1. Trigger dynamic model discovery refresh via Admin API (`POST /admin/discovery/refresh`) to drop deleted endpoints.
  2. The gateway circuit-breaker automatically marks these 404 routes as dead so client requests route around them.

---

### 🟡 10. Groq
- **Status:** Decommissioned Model Requested
- **Logged Error Types:** `model_gone` (17)
- **Affected Routes:**
  - `Groq/meta-llama/llama-4-scout-17b-16e-instruct`
- **Sample Log Message:**
  ```json
  {"level":"WARNING","logger":"orchestration.executor","msg":"ADAPTER ERROR route=Groq/meta-llama/llama-4-scout-17b-16e-instruct error=model_gone msg=model_gone: {\"error\":{\"message\":\"The model does not exist or you do not have access to it.\",\"type\":\"invalid_request_error\",\"code\":\"model_not_found\"}}"}
  ```
- **Remediation:**
  1. Groq's active live models are `llama-3.3-70b-versatile`, `llama-3.1-8b-instant`, and `qwen/qwen3.6-27b`. Avoid legacy scout models.

---

### 🟡 11. OpenRouter (Free Tier)
- **Status:** Free Community Models Empty / Overloaded
- **Logged Error Types:** `empty_response` (170), `json_violated` (28), `rate_limited` (22), `bad_request` (45)
- **Affected Routes:**
  - `OpenRouter/liquid/lfm-2.5-2.6b:free` (returns 0-byte responses)
  - `OpenRouter/poolside/laguna-xs-2.1:free` (empty content)
  - `OpenRouter/nvidia/nemotron-nano-9b-v2:free`
  - `OpenRouter/nvidia/nemotron-3.5-content-safety:free`
  - `OpenRouter/cohere/north-mini-code:free`
  - `OpenRouter/nvidia/nemotron-3.5-lightning:free` (returns unformatted thinking text, violating JSON schema)
- **Sample Log Message:**
  ```json
  {"level":"WARNING","logger":"orchestration.executor","msg":"[taste-json_schema] EMPTY RESPONSE route=OpenRouter/liquid/lfm-2.5-2.6b:free content_len=0 tool_uses=0"}
  {"level":"WARNING","logger":"orchestration.lifecycle","msg":"SERVE FAILED error=empty_response detail=empty_response: no content"}
  ```
- **Remediation:**
  1. Free OpenRouter community models have variable uptime and high load.
  2. Conduit's autonomous taste prober automatically flags and downranks non-compliant models, promoting reliable endpoints.

---

### 🟡 12. Mistral
- **Status:** Preview Model Timeouts
- **Logged Error Types:** `timeout` (8), `auth_exhausted` (298), `bad_request` (154)
- **Affected Routes:**
  - `Mistral/devstral-latest` (slow response causing client timeout)
  - `Mistral/codestral-2508`
- **Sample Log Message:**
  ```json
  {"level":"WARNING","logger":"orchestration.executor","msg":"[taste-json_mode] ADAPTER ERROR route=Mistral/devstral-latest error=timeout msg=timeout:"}
  ```
- **Remediation:**
  1. Use stable production endpoints (`mistral-large-latest`, `mistral-small-latest`, `codestral-latest`).

---

## 3. Priority Action Checklist

### 🔑 Immediate API Key Actions (in `.env`)
- [ ] **`DEEPSEEK_API_KEY`**: Add balance to account or update key.
- [ ] **`CEREBRAS_API_KEY`**: Add payment method on Cerebras Cloud.
- [ ] **`FRIENDLI_API_KEY`**: Replenish credits on Friendli Suite.
- [ ] **`SAMBANOVA_API_KEY`**: Attach credit card / billing method on SambaNova.
- [ ] **`LLM7_API_KEY`**: Generate a fresh key from [dash.llm7.io](https://dash.llm7.io).
- [ ] **`DEEPINFRA_API_KEY`**: Replace placeholder value or clear line.

### 🧹 Model Discovery & Catalog Cleanup
- [ ] Run a live discovery refresh to purge dead Nvidia/Groq endpoints:
  ```bash
  curl -X POST http://127.0.0.1:1338/admin/discovery/refresh -H "Authorization: Bearer 123"
  ```
- [ ] In the Dashboard Arena or Playground, select healthy providers (**GeminiPro**, **Groq**, **Kilo**, **AionLabs**) for guaranteed fast responses.
