"""
Workload classification.

A workload class is the gateway's understanding of what kind of request
this is. The scorer uses workload-conditional weights, so this single
decision changes everything downstream.

Classification is deterministic, cheap, and based only on properties of
the CanonicalRequest. No state, no learning, no surprises.

Override path: if the request has a known caller-supplied hint
(via X-Conduit-Workload header, validated by edge), it wins. Otherwise
we infer.
"""

from __future__ import annotations

import re
from typing import Final

from kernel.types import (
    CanonicalRequest,
    ResponseFormatJsonObject,
    ResponseFormatJsonSchema,
    TextPart,
    ToolResultPart,
    ToolUsePart,
    WorkloadClass,
)

__all__ = ["WorkloadClassifier", "classify_workload"]


# Code detection: count fenced blocks and lines of code-like punctuation density
_FENCE_RE: Final[re.Pattern[str]] = re.compile(r"```")
_CODE_INDICATOR_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(def |class |function |const |let |var |import |from |#include|=>|public |private )",
)


def classify_workload(req: CanonicalRequest) -> WorkloadClass:
    return WorkloadClassifier().classify(req)


class WorkloadClassifier:
    """
    Stateless classifier. Subclassable for per-tenant customization later.

    Order matters: the first rule that matches wins. The order is
    calibrated so that the most specific signal trumps generic shape.
    """

    # Tunable thresholds — calibrated against a corpus in test_calibration.
    _CODE_FENCE_THRESHOLD: int = 2
    _CODE_DENSITY_THRESHOLD: float = 0.18
    _CODE_INDICATOR_THRESHOLD: int = 3
    _ESSAY_TOKEN_THRESHOLD: int = 4096
    _BULK_TOKEN_THRESHOLD: int = 32_000

    def classify(self, req: CanonicalRequest) -> WorkloadClass:
        # 1. Internal probe traffic is explicit.
        if self._is_probe(req):
            return WorkloadClass.PROBE

        # 2. Agentic loops: anything with tools defined or tool history in messages.
        if self._is_agent(req):
            return WorkloadClass.AGENT

        # 3. Structured extraction: explicit response format.
        if self._is_extract(req):
            return WorkloadClass.EXTRACT

        # 4. Bulk: very large output budgets dominate the request shape.
        if req.sampling.max_tokens >= self._BULK_TOKEN_THRESHOLD:
            return WorkloadClass.BULK

        # 5. Code-heavy content.
        if self._is_code(req):
            return WorkloadClass.CODE

        # 6. Essay generation: large max_tokens without tools.
        if req.sampling.max_tokens >= self._ESSAY_TOKEN_THRESHOLD:
            return WorkloadClass.ESSAY

        # 7. Default.
        return WorkloadClass.CHAT

    # ----- Predicates ----------------------------------------------------

    @staticmethod
    def _is_probe(req: CanonicalRequest) -> bool:
        return req.workload == WorkloadClass.PROBE

    @staticmethod
    def _is_agent(req: CanonicalRequest) -> bool:
        if req.tools:
            return True
        for m in req.messages:
            for p in m.content.parts:
                if isinstance(p, (ToolUsePart, ToolResultPart)):
                    return True
        return False

    @staticmethod
    def _is_extract(req: CanonicalRequest) -> bool:
        return isinstance(req.response_format, (ResponseFormatJsonObject, ResponseFormatJsonSchema))

    def _is_code(self, req: CanonicalRequest) -> bool:
        text = req.system.text_only() + "\n"
        for m in req.messages:
            for p in m.content.parts:
                if isinstance(p, TextPart):
                    text += p.text + "\n"
                    if len(text) > 30_000:
                        break

        if not text.strip():
            return False

        if len(_FENCE_RE.findall(text)) >= self._CODE_FENCE_THRESHOLD:
            return True

        if len(_CODE_INDICATOR_RE.findall(text)) >= self._CODE_INDICATOR_THRESHOLD:
            return True

        # Density check: high ratio of punctuation in long-enough text.
        if len(text) > 200:
            non_alpha = sum(1 for c in text if not c.isalnum() and not c.isspace())
            if non_alpha / len(text) > self._CODE_DENSITY_THRESHOLD:
                return True

        return False
