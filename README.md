# Conduit Gateway

A multi-provider LLM gateway with adaptive routing, reliability engineering,
and full observability. One OpenAI-compatible endpoint in front of dozens of
upstream providers — the gateway classifies each request, scores every
available route, and executes with hedging, cascading, and circuit breaking.

## Architecture

```
edge/           HTTP/WS surface: OpenAI, Anthropic, Ollama wire protocols;
                admission, backpressure, blast-door middleware
orchestration/  The request lifecycle: strategy selection (solo/hedged/
                cascade), stream multiplexer, singleflight, degradation
brain/          Routing intelligence: workload classification, Beta-posterior
                bandit, fast-path cache, session affinity, IQ scoring
state/          StateBus fanout, route registry, circuits, key vault,
                budgets, rate limits, persistence
effects/        Provider adapters, model discovery, learning loops
telemetry/      OpenTelemetry, Prometheus, hash-chained audit log, dashboard
kernel/         Types, clock abstraction, errors, concurrency primitives
```

Flow: `edge` → `orchestration` → `brain` (route decision) → `effects` (adapter
call) → outcomes fan out through `state` (bandit learning, billing, circuits).

## Running

```bat
py -m venv .venv && .venv\Scripts\pip install -e ".[dev]"
copy .env.example .env      # fill in provider keys + a strong admin token
a.bat                       # uvicorn edge.app:app on 127.0.0.1:1338
```

Health: `GET /healthz` · Admin: `GET /admin/health` (send
`Authorization: Bearer <CONDUIT__ADMIN__TOKEN>`) · Dashboard: `dashboard/`
(WS auth via the `conduit-auth-<token>` subprotocol).

## Development

- Tests: `py -m pytest tests -q` (673 tests; markers: `live`, `soak`,
  `benchmark`, `security`)
- Quality gate: `py -m ops.gate_quality_ratchet` — current lint/type debt is
  frozen in `.mypy-baseline.txt` / `.ruff-baseline.txt`; only regressions
  fail. Fix debt, then re-freeze with `--regenerate`.
- Format: `py -m ruff format --check .` must be clean. Raw `py -m ruff check .`
  reports the frozen debt by design; the ratchet above is what gates.
- Type discipline: strict mypy over **all** packages; `kernel/state/ops`
  additionally forbid raw `time.*` and stray `asyncio.create_task` (enforced
  in CI by grep gates - use `kernel/clock.py` / `kernel/concurrency.py`).

## Documentation

- `SPEC.md` - architecture, routing strategies, invariants and gates.
- `AGENTS.md` - layout, verification commands and house rules.
- `PROVIDER_ERRORS_REPORT.md` - observed provider failure taxonomy.

## License

MIT - see `LICENSE`.
