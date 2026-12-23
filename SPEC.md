# Conduit Gateway - Specification

One OpenAI-compatible endpoint in front of many upstream LLM providers. For each
request the gateway classifies the workload, scores the available routes, then
executes the winning route with hedging, cascading and circuit breaking, and
feeds the outcome back into the router.

## 1. Surfaces

| Surface | What it serves |
|---|---|
| `edge/` | HTTP/WS entry points for the OpenAI, Anthropic and Ollama wire protocols; admission control, backpressure, blast-door middleware |
| `orchestration/` | Request lifecycle: strategy selection (solo / hedged / cascade), stream multiplexing, singleflight, degradation |
| `brain/` | Routing intelligence: workload classification, Beta-posterior bandit, fast-path cache, session affinity, IQ scoring |
| `state/` | StateBus fanout, route registry, circuits, key vault, budgets, rate limits, persistence |
| `effects/` | Provider adapters (`openai_compat`, `anthropic`, `gemini`), model discovery, learning loops |
| `telemetry/` | OpenTelemetry, Prometheus, hash-chained audit log, dashboard |
| `kernel/` | Types, clock abstraction, errors, concurrency primitives |
| `ops/` | Quality-ratchet gate, HTTP client, background tasks, deployment config |

Request flow: `edge -> orchestration -> brain (route decision) -> effects
(adapter call) -> state (bandit update, billing, circuits)`.

## 2. Routing strategies

- **solo** - single best-scored route.
- **hedged** - a second route is dispatched after a delay and the first
  acceptable response wins; the loser is cancelled and accounted for.
- **cascade** - on classified failure the request falls through to the next
  route in score order.

Route scoring consumes per-route capability flags (`config/capabilities.yaml`),
observed outcomes, and honest context limits, so a model advertising 128k but
reliably serving 32k is scored on 32k.

## 3. Configuration

- `config/providers.yaml` - providers, endpoints and model injection.
- `config/capabilities.yaml` - per-model capability and IQ overrides.
- `.env` (never committed) - provider API keys, read flat from the environment;
  multiple keys per provider are comma-separated and rotated by the key vault.
  `.env.example` lists every recognised variable name.

## 4. Invariants the code enforces

- `kernel/clock.py` and `kernel/concurrency.py` are the only sanctioned sources
  of time and task creation inside `kernel/`, `state/` and `ops/`; raw `time.*`
  and stray `asyncio.create_task` fail the CI grep gates.
- Strict mypy over every package (`disallow_any_generics`,
  `disallow_untyped_defs`, `warn_unreachable`, ...).
- A classified error always carries a stable `ErrorClass`; adapters never leak a
  raw library exception across the `effects` boundary.

## 5. Quality gates

| Gate | Command | Expected on this tree |
|---|---|---|
| Tests | `py -m pytest tests -q` | green |
| Format | `py -m ruff format --check .` | clean |
| Ratchet | `py -m ops.gate_quality_ratchet` | pass (authoritative) |
| Raw lint | `py -m ruff check .` | reports frozen debt by design |
| Raw types | `py -m mypy .` | reports frozen debt by design |

`ops/gate_quality_ratchet.py` freezes existing lint/type debt in
`.ruff-baseline.txt` / `.mypy-baseline.txt`; only *regressions* fail, so the
baseline can only shrink.

## 6. Non-goals

- Not a billing product: the cost accounting exists to route and to budget, not
  to invoice.
- Not a prompt library or an agent framework; it is transport, routing and
  reliability for LLM calls.
