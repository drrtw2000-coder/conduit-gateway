"""
Classified error taxonomy for the gateway.

Every upstream failure, timeout, and capability mismatch is mapped to an
``ErrorClass`` enum value. The set membership of each class determines:

  - ``is_transient``          : should the executor retry on another arm?
  - ``is_permanent``          : should the key vault kill this key?
  - ``is_content_policy``     : is this a safety/policy event?
  - ``is_tenant_admission``   : did the tenant's policy reject this?
  - ``is_capability_mismatch``: did the route lack a needed capability?
  - ``opens_circuit``         : should the route's circuit breaker open?
  - ``default_cooldown_s``    : how long to keep the circuit open

Special accounting class:
  - ``CLIENT_DISCONNECT``     : the consumer (client or hedge-loser cancel)
                                abandoned the request. NOT a route failure.
                                Tokens consumed before cancel are reported to
                                the budget so rate limits stay accurate, but
                                the circuit stays closed and the key is not
                                penalised. is_transient/is_permanent/
                                is_content_policy all return False, and
                                ``opens_circuit`` is False.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from kernel.clock import Duration
from kernel.telemetry import UpstreamTelemetry

__all__ = [
    "ClassifiedError",
    "ErrorClass",
    "GatewayError",
]


class ErrorClass(StrEnum):
    # --- Upstream availability / response shape ---
    TIMEOUT = "timeout"
    CONNECTION = "connection"
    RATE_LIMITED = "rate_limited"
    UPSTREAM_5XX = "upstream_5xx"
    EMPTY_RESPONSE = "empty_response"
    TRUNCATED = "truncated"

    # --- Consumer-side events (NOT route failures) ---
    CLIENT_DISCONNECT = "client_disconnect"

    # --- Capability negotiation failures ---
    CONTEXT_OVERFLOW = "context_overflow"
    TOOL_UNSUPPORTED = "tool_unsupported"
    JSON_VIOLATED = "json_violated"
    SCHEMA_INVALID = "schema_invalid"
    BAD_REQUEST = "bad_request"

    # --- Permanent credential / availability issues ---
    AUTH_INVALID = "auth_invalid"
    AUTH_EXHAUSTED = "auth_exhausted"
    PAYMENT_REQUIRED = "payment_required"
    MODEL_GONE = "model_gone"
    PROVIDER_BLOCKED = "provider_blocked"

    # --- Safety / policy events ---
    CONTENT_FILTERED = "content_filtered"
    CONTEXT_FILTERED = "context_filtered"

    # --- Tenant admission policy ---
    BUDGET_EXCEEDED = "budget_exceeded"
    POLICY_DENIED = "policy_denied"

    # --- Catch-alls ---
    MALFORMED_RESPONSE = "malformed_response"
    UNKNOWN = "unknown"

    @property
    def is_transient(self) -> bool:
        return self in _TRANSIENT

    @property
    def is_capability_mismatch(self) -> bool:
        return self in _CAPABILITY_MISMATCH

    @property
    def is_permanent(self) -> bool:
        return self in _PERMANENT

    @property
    def is_content_policy(self) -> bool:
        return self in _CONTENT

    @property
    def is_tenant_admission(self) -> bool:
        return self in _TENANT_ADMISSION

    @property
    def is_client_disconnect(self) -> bool:
        return self is ErrorClass.CLIENT_DISCONNECT

    @property
    def opens_circuit(self) -> bool:
        return self in _OPENS_CIRCUIT

    @property
    def default_cooldown_s(self) -> float:
        return _COOLDOWN.get(self, 30.0)


# ---------------------------------------------------------------------------
# Classification sets
# ---------------------------------------------------------------------------
# Each set is derived from the others to make the invariants explicit and
# to make it impossible for a new ErrorClass to silently end up in the wrong
# category. If you add a new class, update the appropriate set below.

_TRANSIENT: Final[frozenset[ErrorClass]] = frozenset(
    {
        ErrorClass.TIMEOUT,
        ErrorClass.CONNECTION,
        ErrorClass.RATE_LIMITED,
        ErrorClass.UPSTREAM_5XX,
        ErrorClass.EMPTY_RESPONSE,
        ErrorClass.TRUNCATED,
    }
)

_CAPABILITY_MISMATCH: Final[frozenset[ErrorClass]] = frozenset(
    {
        ErrorClass.CONTEXT_OVERFLOW,
        ErrorClass.TOOL_UNSUPPORTED,
        ErrorClass.JSON_VIOLATED,
        ErrorClass.SCHEMA_INVALID,
        ErrorClass.BAD_REQUEST,
    }
)

_PERMANENT: Final[frozenset[ErrorClass]] = frozenset(
    {
        ErrorClass.AUTH_INVALID,
        ErrorClass.AUTH_EXHAUSTED,
        ErrorClass.PAYMENT_REQUIRED,
        ErrorClass.MODEL_GONE,
        ErrorClass.PROVIDER_BLOCKED,
    }
)

_CONTENT: Final[frozenset[ErrorClass]] = frozenset(
    {
        ErrorClass.CONTENT_FILTERED,
        ErrorClass.CONTEXT_FILTERED,
    }
)

_TENANT_ADMISSION: Final[frozenset[ErrorClass]] = frozenset(
    {
        ErrorClass.BUDGET_EXCEEDED,
        ErrorClass.POLICY_DENIED,
    }
)

# CLIENT_DISCONNECT is intentionally absent from all of the above. It is
# an ACCOUNTING-only signal: tokens consumed before cancel are reported so
# rate limits and spend tracking stay accurate, but the route's circuit
# and the key's lifecycle are not touched.

# A failure opens the route's circuit breaker unless explicitly excluded.
# EMPTY_RESPONSE and TRUNCATED are excluded because they are common with
# certain providers and would cause cascading blacklisting.
# Key-level errors (AUTH_INVALID, PAYMENT_REQUIRED, PROVIDER_BLOCKED) are
# handled by the KeyVault — they should NOT open the route-level circuit
# breaker as long as other keys are available. The route breaker only opens
# if ALL keys are dead (AUTH_EXHAUSTED) or the model is gone (MODEL_GONE).
_OPENS_CIRCUIT: Final[frozenset[ErrorClass]] = (
    (_TRANSIENT - {ErrorClass.EMPTY_RESPONSE, ErrorClass.TRUNCATED})
    | {ErrorClass.AUTH_EXHAUSTED, ErrorClass.MODEL_GONE}
    | _CONTENT
)


_COOLDOWN: Final[dict[ErrorClass, float]] = {
    ErrorClass.AUTH_INVALID: 600.0,
    ErrorClass.AUTH_EXHAUSTED: 600.0,
    ErrorClass.PAYMENT_REQUIRED: 600.0,
    ErrorClass.MODEL_GONE: 600.0,
    ErrorClass.PROVIDER_BLOCKED: 600.0,
    ErrorClass.RATE_LIMITED: 60.0,
    ErrorClass.TIMEOUT: 30.0,
    ErrorClass.CONNECTION: 30.0,
    ErrorClass.UPSTREAM_5XX: 30.0,
    ErrorClass.CONTENT_FILTERED: 300.0,
    ErrorClass.CONTEXT_FILTERED: 300.0,
    ErrorClass.CLIENT_DISCONNECT: 0.0,
}


# ---------------------------------------------------------------------------
# Exception types
# ---------------------------------------------------------------------------
@dataclass
class ClassifiedError(Exception):
    """A classified error with error class and optional upstream message.

    ``cls`` is the ``ErrorClass`` value. ``message`` is a human-readable
    description (truncated to 200 chars in ``__str__``). ``provider_message``
    carries the raw upstream error body if available. ``retry_after`` is a
    parsed duration hint from rate-limit headers, if any.
    """

    cls: ErrorClass
    message: str
    provider_message: str | None = None
    retry_after: Duration | None = None
    telemetry: UpstreamTelemetry | None = None

    def __post_init__(self) -> None:
        super().__init__(self.message)

    def __str__(self) -> str:
        head = f"{self.cls.value}: {self.message[:200]}"
        if self.provider_message:
            head += f" | upstream: {self.provider_message[:200]}"
        return head

    def __repr__(self) -> str:
        return (
            f"ClassifiedError(cls={self.cls!r}, message={self.message!r}, "
            f"provider_message={self.provider_message!r}, "
            f"retry_after={self.retry_after!r})"
        )


class GatewayError(Exception):
    """Gateway-level error with HTTP status, suitable for direct HTTP emission.

    Wraps a ClassifiedError (in ``cause``) when the gateway translates an
    upstream failure into an HTTP status. ``status`` is the HTTP code;
    ``detail`` is the human-readable message that will become the response
    body.
    """

    __slots__ = ("cause", "detail", "status")

    def __init__(
        self,
        status: int,
        detail: str,
        cause: ClassifiedError | None = None,
    ) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail
        self.cause = cause

    def __str__(self) -> str:
        return f"[{self.status}] {self.detail}"

    def __repr__(self) -> str:
        return f"GatewayError(status={self.status}, detail={self.detail!r}, cause={self.cause!r})"
