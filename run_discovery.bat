@echo off
REM ============================================================================
REM  run_discovery.bat — Run ONLY the model-discovery suite without the conduit.
REM ============================================================================
REM
REM  WHAT IT DOES
REM  ---------------------------------------------------------------------------
REM  This runs the standalone discovery runner (run_discovery.py), which calls
REM  ModelDiscovery.discover() directly. It does NOT boot the FastAPI/Conduit
REM  gateway, the BackgroundLoop, telemetry, StateBus, or orchestration.
REM
REM  The result is persisted to data\discovery_cache.json (the same cache the
REM  conduit reads at boot), so you can inspect what models each provider would
REM  advertise without starting the server.
REM
REM
REM  USAGE
REM  ---------------------------------------------------------------------------
REM  To discover models for ALL configured providers:
REM
REM      run_discovery.bat
REM
REM  To restrict discovery to a specific subset of providers:
REM
REM      run_discovery.bat Groq Cerebras
REM
REM  To run with verbose debug logs:
REM
REM      run_discovery.bat Ollama --debug
REM
REM
REM  COMMON CASES
REM  ---------------------------------------------------------------------------
REM  • Provider takes no API key (e.g. Ollama)  -> works out of the box.
REM  • Provider needs a key (e.g. Groq, Nvidia) -> key must already be in
REM      .env (it is read via providers.yaml env_keys). The .env file is
REM      hydrated automatically before the config is loaded.
REM  • Passed provider not in config\providers.yaml -> no provider discovered,
REM      the run still exits cleanly; double-check the provider name spelling.
REM
REM
REM  EXIT CODES
REM  ---------------------------------------------------------------------------
REM  0   success / discovery completed
REM  130 aborted by the user (Ctrl+C / Ctrl+Break)
REM
REM ============================================================================

REM ---------------------------------------------------------------------------
REM CD to this script's directory so relative paths (config\, data\, .env) work
REM no matter where the script is launched from.
REM ---------------------------------------------------------------------------
cd /d "%~dp0"

REM ---------------------------------------------------------------------------
REM IMPORTANT: we invoke the repo venv python by its absolute path (.venv by
REM default) rather than the bare "python" / "py" commands.
REM ---------------------------------------------------------------------------
REM Background: some machines have a stale/roaming VIRTUAL_ENV (or an early
REM PATH entry) left over from another project, which makes the
REM plain "py" / "python" launchers resolve to the WRONG interpreter — one that
REM won't have this repo's packages (e.g. it fails with "No module named 'h2'"
REM when httpx uses http2=True). Pointing straight at .venv\Scripts\python.exe
REM makes the script deterministic regardless of that contamination.
REM ---------------------------------------------------------------------------
REM Pick the python to run. Set PY_EXE to a custom interpreter to override.
if not defined PY_EXE (
    if exist ".venv\Scripts\python.exe" (
        set "PY_EXE=.venv\Scripts\python.exe"
    ) else (
        set "PY_EXE=py"
    )
)

REM Pass every argument through to the Python runner (providers, --debug, etc).
"%PY_EXE%" run_discovery.py %*

REM Preserve the exit code from the runner.
exit /b %ERRORLEVEL%