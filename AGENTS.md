# AGENTS.md - working notes for this repository

This file describes how the code is built and how to verify a change. It is
addressed to a human or an AI agent contributing to Conduit Gateway.

## Honest provenance

This repository was written with heavy AI assistance (an agent-driven
workflow), reviewed and directed by a human author. This file is the record of
that process; commit messages are terse and carry no AI attribution. The
current tree contains no vendored or copied third-party code - the only
third-party code is the declared dependency set in `pyproject.toml`.

## Layout

See `SPEC.md` section 1. In short:

```
edge/          wire protocols + middleware
orchestration/ request lifecycle, strategies, streaming
brain/         routing intelligence
state/         state bus, routes, circuits, vault
effects/       provider adapters + discovery
telemetry/     otel, prometheus, audit log, dashboard
kernel/        types, clock, errors, concurrency
ops/           quality gate, http client, background, deploy
config/        providers.yaml, capabilities.yaml
tests/         unit, integration, edge, orchestration
```

## Verify before you claim anything

```bat
py -m ruff format --check .    REM formatting - must be clean
py -m pytest tests -q          REM full suite - must be green
py -m ops.gate_quality_ratchet REM lint/type/coverage ratchet - authoritative
```

The ratchet is the authoritative lint/type gate. Raw `ruff check .` and
`mypy .` are **expected to report debt** on this tree: the repo carries a
frozen baseline (`.ruff-baseline.txt`) and the ratchet fails only on
*regressions*. Do not silence a red raw run by re-freezing the baseline unless
you actually removed debt.

## House rules

1. **No raw time.** Use `kernel/clock.py`. No `asyncio.create_task` outside
   `kernel/concurrency.py` in `kernel/`, `state/`, `ops/`. CI greps for both.
2. **Adapters do not leak exceptions.** Classify through
   `effects/adapters/_errors.py` and raise `ClassifiedError`.
3. **Every new route capability needs a config entry** in
   `config/capabilities.yaml`, with an honest `honest_context` when the
   advertised one is optimistic.
4. **Tests are the spec.** A behaviour change lands with a test that fails
   before it and passes after.
5. **No secrets in the tree.** Keys come from the environment only; `.env` is
   ignored and must stay that way.

## Local run

```bat
py -m venv .venv && .venv\Scripts\pip install -e ".[dev]"
copy .env.example .env      REM then fill in keys + an admin token
a.bat                       REM uvicorn edge.app:app on 127.0.0.1:1338
```
