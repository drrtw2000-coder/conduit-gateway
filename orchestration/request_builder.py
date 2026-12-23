"""Provider request lowering utilities."""

from __future__ import annotations

from effects.adapters.protocol import ProviderRequest
from kernel.clock import Monotonic
from kernel.types import CanonicalRequest, Route

__all__ = ["ProviderRequestBuilder"]


class ProviderRequestBuilder:
    """Build a ProviderRequest from a canonical request and route."""

    def __init__(self, canonical: CanonicalRequest, route: Route) -> None:
        self.canonical = canonical
        self.route = route

    def build(
        self,
        *,
        deadline: Monotonic | None = None,
        stream: bool | None = None,
    ) -> ProviderRequest:
        return ProviderRequest(
            canonical=self.canonical,
            route=self.route,
            deadline=deadline or self.canonical.deadline,
            stream=self.canonical.stream if stream is None else stream,
        )
