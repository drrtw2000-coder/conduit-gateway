"""P8/G1+G2 — quality ratchet gate.

Freezes the CURRENT lint/type debt and fails only on regressions:

- mypy (strict, extended scope per P8/G2): errors aggregated per
  (file, error-code). A file+code pair exceeding its baseline count, or a
  pair absent from the baseline, fails the gate. Line numbers shift with
  edits, so exact-line matching would false-trigger constantly.
- ruff: total error count must not exceed the baseline count.

Usage:
    py -m ops.gate_quality_ratchet              # run the gate
    py -m ops.gate_quality_ratchet --regenerate # re-freeze baselines
"""

from __future__ import annotations

import subprocess
import sys
from collections import Counter
from pathlib import Path

__all__ = ["main"]

ROOT = Path(__file__).resolve().parent.parent
MYPY_BASELINE = ROOT / ".mypy-baseline.txt"
RUFF_BASELINE = ROOT / ".ruff-baseline.txt"
COV_BASELINE = ROOT / ".cov-baseline.txt"

# P8/G2: the five packages phase0.yml never type-checked, added to the
# original kernel/state/ops/tests scope.
MYPY_TARGETS = [
    "kernel",
    "state",
    "ops",
    "tests",
    "orchestration",
    "edge",
    "effects",
    "brain",
    "telemetry",
]


def _run(cmd: list[str]) -> str:
    proc = subprocess.run(
        cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    return proc.stdout + proc.stderr


def _mypy_counts() -> Counter[tuple[str, str]]:
    out = _run([sys.executable, "-m", "mypy", "--strict", *MYPY_TARGETS])
    counts: Counter[tuple[str, str]] = Counter()
    for line in out.splitlines():
        # path:line: error: message [code]  (line must not key the ratchet —
        # it shifts with every edit; (file, code) is the stable unit)
        if ": error:" not in line:
            continue
        path_part, _, rest = line.partition(": error:")
        path_part = path_part.rsplit(":", 1)[0]  # strip trailing :line
        code = rest.rpartition("[")[2].rstrip("]") or "unknown"
        # POSIX-style keys so the baseline is identical on Windows and Linux.
        counts[(path_part.strip().replace("\\", "/"), code)] += 1
    return counts


def _ruff_total() -> int:
    out = _run([sys.executable, "-m", "ruff", "check", "."])
    for line in out.splitlines():
        if line.startswith("Found ") and " error" in line:
            return int(line.split()[1])
    return 0


def _coverage_pct() -> float:
    """kernel coverage (P8/G2). Perf-budget tests are excluded: coverage
    tracing overhead breaks their millisecond assertions."""
    out = _run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests",
            "-q",
            "-m",
            "not benchmark",
            "--cov=kernel",
            "--cov-report=term",
        ]
    )
    for line in out.splitlines():
        if line.startswith("TOTAL"):
            return float(line.split()[-1].rstrip("%"))
    return 0.0


def _load_pairs(path: Path) -> dict[tuple[str, str], int]:
    baseline: dict[tuple[str, str], int] = {}
    if not path.exists():
        return baseline
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        file_part, code_part, count_part = line.split("|")
        baseline[(file_part.replace("\\", "/"), code_part)] = int(count_part)
    return baseline


def _save_pairs(path: Path, counts: Counter[tuple[str, str]]) -> None:
    rows = sorted(f"{f}|{c}|{n}" for (f, c), n in counts.items())
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    regenerate = "--regenerate" in argv

    mypy_counts = _mypy_counts()
    if regenerate:
        _save_pairs(MYPY_BASELINE, mypy_counts)
        print(
            f"mypy baseline frozen: {sum(mypy_counts.values())} errors, "
            f"{len(mypy_counts)} file/code pairs"
        )
    else:
        baseline = _load_pairs(MYPY_BASELINE)
        regressions = []
        for pair, count in mypy_counts.items():
            if count > baseline.get(pair, 0):
                regressions.append(
                    f"  {pair[0]} [{pair[1]}]: {count} > baseline {baseline.get(pair, 0)}"
                )
        if regressions:
            print(f"mypy ratchet FAILED — {len(regressions)} regression(s):")
            print("\n".join(regressions[:20]))
            return 1
        print(
            f"mypy ratchet OK — {sum(mypy_counts.values())} errors "
            f"(baseline {sum(baseline.values())}), no new file/code pairs over baseline"
        )

    ruff_total = _ruff_total()
    ruff_baseline = int(RUFF_BASELINE.read_text().strip()) if RUFF_BASELINE.exists() else 0
    if regenerate:
        RUFF_BASELINE.write_text(f"{ruff_total}\n", encoding="utf-8")
        print(f"ruff baseline frozen: {ruff_total} errors")
    elif ruff_total > ruff_baseline:
        print(f"ruff ratchet FAILED — {ruff_total} errors > baseline {ruff_baseline}")
        return 1
    else:
        print(f"ruff ratchet OK — {ruff_total} errors (baseline {ruff_baseline})")

    cov_pct = _coverage_pct()
    cov_baseline = float(COV_BASELINE.read_text().strip()) if COV_BASELINE.exists() else 0.0
    if regenerate:
        COV_BASELINE.write_text(f"{cov_pct}\n", encoding="utf-8")
        print(f"coverage baseline frozen: {cov_pct}%")
    elif cov_pct < cov_baseline:
        print(f"coverage ratchet FAILED — {cov_pct}% < baseline {cov_baseline}%")
        return 1
    else:
        print(f"coverage ratchet OK — {cov_pct}% (baseline {cov_baseline}%)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
