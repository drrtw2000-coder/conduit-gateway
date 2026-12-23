"""SAST gate: run Bandit over the source packages inside the pytest run.

This wires static security analysis into the normal test suite so a regression
that introduces a high-severity finding breaks CI. Bandit is invoked the same
way as CI would: HIGH severity only, with the config in ``pyproject.toml``
(``[tool.bandit]``). If Bandit is not installed the test is skipped rather than
hard-failing environments that haven't provisioned it.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PACKAGES = [
    "brain",
    "edge",
    "kernel",
    "orchestration",
    "effects",
    "state",
    "ops",
    "telemetry",
]


@pytest.mark.security
def test_bandit_high_severity_clean():
    bandit = shutil.which("bandit") or _module_bandit()
    if bandit is None:
        pytest.skip("bandit not installed; skipping SAST gate")

    cmd = [
        bandit,
        "-c",
        str(REPO_ROOT / "pyproject.toml"),
        "-lll",  # HIGH severity only
        "-r",
        *SOURCE_PACKAGES,
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )

    # Bandit exits non-zero when it finds issues at the requested severity.
    assert proc.returncode == 0, (
        "Bandit reported HIGH-severity security issues:\n" + (proc.stdout or proc.stderr)[-4000:]
    )


def _module_bandit() -> str | None:
    """Best-effort path to the bandit console script via the current interpreter."""
    script = Path(sys.executable).parent / "bandit"
    if script.is_file():
        return str(script)
    return None
