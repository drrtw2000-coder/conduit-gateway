"""
Core type definitions for the gateway.

This module is the single source of truth for the data structures that
flow through the orchestration: the canonical request, normalised
response, route metadata, posterior/circuit state, and the outcome
events emitted to the state bus.

Design notes
------------
- Every dataclass is ``frozen=True, slots=True`` for immutability and
  memory efficiency. The hot path (request lifecycle) allocates many
  short-lived instances of these; slots keep the per-instance memory
  footprint minimal and prevent accidental field assignment.
- ``NewType`` wrappers (``RequestId``, ``RouteKey``, etc.) are used
  at API boundaries to prevent string-mixing bugs. Internally they
  are plain ``str`` and have zero runtime cost.
- The ``Outcome`` dataclass carries a ``bill_tenant`` flag that gates
  whether ``StateBus.emit`` charges the tenant for the attempt.
  Hedging and cascading are internal reliability mechanisms: only the
  winning response is billed to the user's daily budget. Losing
  attempts are absorbed by the gateway as operational cost.

  ``bill_tenant`` defaults to ``True`` so every existing call site
  that constructs an ``Outcome`` continues to bill exactly as before.
  The lifecycle explicitly sets it to ``False`` for hedge losers and
  failed cascade attempts.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Flag, StrEnum, auto
from typing import Final, Literal, TypeAlias

from kernel.clock import Monotonic, WallTime
from kernel.identity import (
    ModelName,
    ProviderName,
    RequestId,
    RouteKey,
    SessionId,
    TenantId,
)
from kernel.telemetry import UpstreamTelemetry

__all__ = [
    "BetaPosterior",
    "CanonicalRequest",
    "Capability",
    "CircuitState",
    "CircuitStatus",
    "Content",
    "ContentPart",
    "CostModel",
    "EvalOutcome",
    "FinishReason",
    "ImagePart",
    "Message",
    "NormalizedChunk",
    "NormalizedResponse",
    "Outcome",
    "ResponseFormat",
    "Role",
    "Route",
    "RouteSnapshot",
    "RouteState",
    "SamplingParams",
    "TextPart",
    "Tool",
    "ToolChoice",
    "ToolResultPart",
    "ToolUsePart",
    "WorkloadClass",
]


POSTERIOR_HALF_LIFE_S: Final[float] = 1800.0
POSTERIOR_IDLE_THRESHOLD_S: Final[float] = 60.0


# ---------------------------------------------------------------------------
# Capability (bit flag)
# ---------------------------------------------------------------------------
class Capability(Flag):
    NONE = 0
    CHAT = auto()
    STREAMING = auto()
    TOOLS = auto()
    TOOLS_PARALLEL = auto()
    JSON_MODE = auto()
    JSON_SCHEMA = auto()
    VISION = auto()
    AUDIO_INPUT = auto()
    SYSTEM_PROMPT = auto()
    STOP_SEQUENCES = auto()
    LONG_CONTEXT = auto()
    REASONING = auto()
    PROMPT_CACHE = auto()
    PARALLEL_OUTPUTS = auto()
    CODE_TUNED = auto()

    @classmethod
    def parse(cls, names: list[str] | str) -> "Capability":
        if isinstance(names, str):
            names = [n.strip() for n in names.split(",") if n.strip()]
        out = cls.NONE
        for name in names:
            upper = name.upper()
            try:
                out |= cls[upper]
            except KeyError as exc:
                raise ValueError(f"unknown capability: {name}") from exc
        return out

    def names(self) -> list[str]:
        if self == Capability.NONE:
            return []
        return sorted(
            c.name
            for c in Capability
            if c != Capability.NONE and c.name and (self.value & c.value) == c.value
        )


# ---------------------------------------------------------------------------
# Workload classification
# ---------------------------------------------------------------------------
class WorkloadClass(StrEnum):
    CHAT = "chat"
    CODE = "code"
    EXTRACT = "extract"
    ESSAY = "essay"
    AGENT = "agent"
    BULK = "bulk"
    PROBE = "probe"
    MAX = "max"  # Added for gateway-max (Quality/IQ Optimal)
    TURBO = "turbo"  # Added for gateway-turbo (Speed Optimal)


Role: TypeAlias = Literal["system", "user", "assistant", "tool"]


# ---------------------------------------------------------------------------
# Content parts
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class TextPart:
    text: str

    def char_count(self) -> int:
        return len(self.text)


@dataclass(frozen=True, slots=True)
class ImagePart:
    mime: str
    data: bytes | str
    detail: Literal["low", "high", "auto"] = "auto"

    def approx_tokens(self) -> int:
        return 765 if self.detail == "high" else 85


@dataclass(frozen=True, slots=True)
class ToolUsePart:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True, slots=True)
class ToolResultPart:
    tool_use_id: str
    text: str
    is_error: bool = False


ContentPart: TypeAlias = TextPart | ImagePart | ToolUsePart | ToolResultPart


@dataclass(frozen=True, slots=True)
class Content:
    parts: tuple[ContentPart, ...]

    @classmethod
    def text(cls, s: str) -> "Content":
        return cls(parts=(TextPart(text=s),))

    @classmethod
    def empty(cls) -> "Content":
        return cls(parts=())

    @property
    def is_empty(self) -> bool:
        return not self.parts

    def text_only(self) -> str:
        return "\n".join(p.text for p in self.parts if isinstance(p, TextPart))

    def char_count(self) -> int:
        return sum(p.char_count() for p in self.parts if isinstance(p, TextPart))

    def has_images(self) -> bool:
        return any(isinstance(p, ImagePart) for p in self.parts)

    def has_tool_uses(self) -> bool:
        return any(isinstance(p, ToolUsePart) for p in self.parts)

    def has_tool_results(self) -> bool:
        return any(isinstance(p, ToolResultPart) for p in self.parts)


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: Content


# ---------------------------------------------------------------------------
# Tool / tool choice / response format
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Tool:
    name: str
    description: str
    parameters_json: str

    @property
    def parameters_hash(self) -> bytes:
        return hashlib.blake2b(self.parameters_json.encode(), digest_size=16).digest()


@dataclass(frozen=True, slots=True)
class ToolChoiceAuto:
    pass


@dataclass(frozen=True, slots=True)
class ToolChoiceNone:
    pass


@dataclass(frozen=True, slots=True)
class ToolChoiceRequired:
    pass


@dataclass(frozen=True, slots=True)
class ToolChoiceNamed:
    name: str


ToolChoice: TypeAlias = ToolChoiceAuto | ToolChoiceNone | ToolChoiceRequired | ToolChoiceNamed


@dataclass(frozen=True, slots=True)
class ResponseFormatText:
    pass


@dataclass(frozen=True, slots=True)
class ResponseFormatJsonObject:
    pass


@dataclass(frozen=True, slots=True)
class ResponseFormatJsonSchema:
    name: str
    schema_json: str
    strict: bool = False

    @property
    def schema_hash(self) -> bytes:
        return hashlib.blake2b(self.schema_json.encode(), digest_size=16).digest()


ResponseFormat: TypeAlias = ResponseFormatText | ResponseFormatJsonObject | ResponseFormatJsonSchema


# ---------------------------------------------------------------------------
# Sampling / canonical request
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SamplingParams:
    max_tokens: int
    temperature: float = 1.0
    top_p: float | None = None
    top_k: int | None = None
    stop: tuple[str, ...] = ()
    seed: int | None = None
    n: int = 1
    # Groq / hybrid reasoning controls (passthrough to OpenAI-compat providers).
    # Qwen 3.6 27B: reasoning_effort in {"none", "default"}
    # GPT-OSS: reasoning_effort in {"low", "medium", "high"}
    # reasoning_format in {"parsed", "raw", "hidden"} (mutually exclusive
    # with include_reasoning per Groq docs).
    reasoning_effort: str | None = None
    reasoning_format: str | None = None
    include_reasoning: bool | None = None


@dataclass(frozen=True, slots=True)
class CanonicalRequest:
    id: RequestId
    tenant: TenantId
    session: SessionId
    received_at: Monotonic
    deadline: Monotonic

    system: Content
    messages: tuple[Message, ...]
    tools: tuple[Tool, ...]
    tool_choice: ToolChoice
    response_format: ResponseFormat
    sampling: SamplingParams
    stream: bool

    requested_model: ModelName | None
    requested_provider: ProviderName | None

    workload: WorkloadClass | None = None
    estimated_input_tokens: int | None = None
    capability_requirement: Capability | None = None
    bypass_cache: bool = False
    bypass_fast_path: bool = False
    is_arena: bool = False

    def char_count(self) -> int:
        return self.system.char_count() + sum(m.content.char_count() for m in self.messages)


# ---------------------------------------------------------------------------
# Cost / route / circuit / posterior
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class CostModel:
    input_per_1m_usd: float
    output_per_1m_usd: float

    @classmethod
    def free(cls) -> "CostModel":
        return cls(input_per_1m_usd=0.0, output_per_1m_usd=0.0)

    def estimate(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * self.input_per_1m_usd / 1_000_000
            + output_tokens * self.output_per_1m_usd / 1_000_000
        )


@dataclass(frozen=True, slots=True)
class Route:
    key: RouteKey
    provider: ProviderName
    model: ModelName
    capabilities: Capability
    advertised_context: int
    honest_context: int
    adapter_name: str
    iq_curated: int
    cost: CostModel
    max_output_tokens: int | None = None
    enabled: bool = True
    priority_hint: float = 1.0

    def supports(self, required: Capability) -> bool:
        if required == Capability.NONE:
            return True
        return (self.capabilities.value & required.value) == required.value


class CircuitState(StrEnum):
    CLOSED = "closed"
    HALF_OPEN = "half_open"
    OPEN = "open"


@dataclass(frozen=True, slots=True)
class CircuitStatus:
    state: CircuitState
    open_until: Monotonic | None
    reason: str | None
    consecutive_opens: int
    last_close_attempt: Monotonic | None


@dataclass(frozen=True, slots=True)
class BetaPosterior:
    alpha: float
    beta: float

    @classmethod
    def prior(cls) -> "BetaPosterior":
        return cls(alpha=2.0, beta=4.0)

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    def updated(self, success: bool, weight: float = 1.0) -> "BetaPosterior":
        if success:
            return BetaPosterior(alpha=self.alpha + weight, beta=self.beta)
        return BetaPosterior(alpha=self.alpha, beta=self.beta + weight)

    def decayed(self, factor: float) -> "BetaPosterior":
        # ARCHITECTURAL FIX: Floor at 1.0 to prevent U-shaped distributions
        return BetaPosterior(alpha=max(1.0, self.alpha * factor), beta=max(1.0, self.beta * factor))


@dataclass(frozen=True, slots=True)
class RouteState:
    circuit: CircuitStatus
    success_posterior: BetaPosterior
    latency_ewma_s: float
    latency_p95_s: float
    last_event_at: Monotonic | None
    iq_observed: float | None
    iq_variance: float | None
    workload_iq: dict[WorkloadClass, float]
    consecutive_failures: int

    def effective_posterior(self, now: Monotonic) -> BetaPosterior:
        # Time-decayed view for read-time consumers (bandit, reliability feature).
        # decayed() is proportional => mean-preserving except under the alpha/beta
        # floor, which drifts a long-idle lopsided posterior toward neutral. The
        # dominant effect is variance-widening => more exploration of idle routes.
        if self.last_event_at is None:
            return self.success_posterior
        dt = float(now) - float(self.last_event_at)
        if dt <= POSTERIOR_IDLE_THRESHOLD_S:
            return self.success_posterior
        return self.success_posterior.decayed(0.5 ** (dt / POSTERIOR_HALF_LIFE_S))


@dataclass(frozen=True, slots=True)
class RouteSnapshot:
    route: Route
    state: RouteState


# ---------------------------------------------------------------------------
# Streaming / response
# ---------------------------------------------------------------------------
FinishReason: TypeAlias = Literal["stop", "length", "tool_calls", "content_filter", "error"]


@dataclass(frozen=True, slots=True)
class NormalizedChunk:
    content_delta: str = ""
    reasoning_delta: str = ""  # NEW
    tool_use_deltas: tuple[ToolUsePart, ...] = ()
    finish_reason: FinishReason | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    telemetry: UpstreamTelemetry | None = None


@dataclass(frozen=True, slots=True)
class NormalizedResponse:
    content: Content
    finish_reason: FinishReason
    prompt_tokens: int
    completion_tokens: int
    served_route: RouteKey
    served_at: WallTime
    latency_s: float
    cost_usd: float
    reasoning: str = ""  # NEW (must be last: only field with a default)


# ---------------------------------------------------------------------------
# Evaluation / outcome
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class EvalOutcome:
    request_id: RequestId
    tenant: TenantId
    route: RouteKey
    workload: WorkloadClass
    score: float
    dimensions: dict[str, float]
    judge_route: RouteKey
    cost_usd: float
    source: Literal["eval_loop", "shadow", "capability_restore"]
    at: Monotonic


@dataclass(frozen=True, slots=True)
class Outcome:
    """
    A per-attempt outcome emitted to the StateBus.

    The bus applies the outcome to two subsystems:

    1. **Tenant billing** via ``tenants.record_usage(cost_usd, tokens)``.
       Gated by ``bill_tenant``: ``True`` charges the tenant's daily
       budget, ``False`` does not.
    2. **Bandit learning** via the route state projector (Beta
       posterior update, latency EWMA). Always applied regardless of
       ``bill_tenant``.

    The ``bill_tenant`` flag exists so hedging and cascading can emit
    per-attempt outcomes for observability and bandit learning without
    double-billing the tenant for the loser's cost. The lifecycle
    sets it to ``False`` for:

    - Hedge losers (the primary or hedge that lost the race)
    - Cascade attempts that failed before a later candidate succeeded
    - All attempts in a fully-failed request

    and to ``True`` for the single winning attempt that produced the
    user's response.

    Default is ``True`` so all existing call sites that don't set the
    flag explicitly continue to bill exactly as before.
    """

    request_id: RequestId
    tenant: TenantId
    route: RouteKey
    workload: WorkloadClass
    succeeded: bool
    error_class: str | None
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    at: Monotonic
    bill_tenant: bool = True
