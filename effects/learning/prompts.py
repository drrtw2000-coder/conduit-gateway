"""
Eval prompts loader.

Loads standing prompts from config/evals/prompts.yaml for use by the eval loop.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import yaml

from kernel.types import WorkloadClass

__all__ = ["EvalPrompt", "load_eval_prompts"]


log = logging.getLogger(__name__)

_SUPPORTED_WORKLOADS = frozenset(
    {
        WorkloadClass.CHAT,
        WorkloadClass.CODE,
        WorkloadClass.EXTRACT,
        WorkloadClass.ESSAY,
        WorkloadClass.AGENT,
        WorkloadClass.BULK,
    }
)


@dataclass(frozen=True, slots=True)
class EvalPrompt:
    id: str
    workload: WorkloadClass
    prompt: str
    reference: str


def load_eval_prompts(path: Path) -> Sequence[EvalPrompt]:
    """Load eval prompts from a YAML file. Returns empty list if file missing."""
    if not path.exists():
        log.warning("Eval prompts file not found: %s", path)
        return []

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        log.error("Eval prompts file must contain a list: %s", path)
        return []

    seen: set[str] = set()
    prompts: list[EvalPrompt] = []
    for item in raw:
        if not isinstance(item, dict):
            log.warning("Skipping non-dict eval prompt entry: %s", item)
            continue
        pid = str(item.get("id", ""))
        if not pid:
            log.warning("Eval prompt entry missing 'id'; skipping")
            continue
        if pid in seen:
            raise ValueError(f"Duplicate eval prompt id: {pid}")
        seen.add(pid)

        wl_str = str(item.get("workload", ""))
        try:
            wl = WorkloadClass(wl_str.lower())
        except ValueError:
            log.warning("Unknown workload '%s' in eval prompt %s; skipping", wl_str, pid)
            continue
        if wl not in _SUPPORTED_WORKLOADS:
            log.warning(
                "Workload %s is not supported for eval prompts (cannot be PROBE); skipping %s",
                wl,
                pid,
            )
            continue

        prompts.append(
            EvalPrompt(
                id=pid,
                workload=wl,
                prompt=str(item.get("prompt", "")),
                reference=str(item.get("reference", "")),
            )
        )

    log.info("Loaded %d eval prompts from %s", len(prompts), path)
    return prompts
