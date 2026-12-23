from __future__ import annotations

from dataclasses import replace

from kernel.clock import deadline_in, duration
from orchestration.request_builder import ProviderRequestBuilder
from tests.adapters.helpers import make_request, make_route


def test_provider_request_builder_defaults_to_canonical_deadline_and_stream() -> None:
    route = make_route()
    request = make_request(route)
    builder = ProviderRequestBuilder(request.canonical, route)

    lowered = builder.build()

    assert lowered.deadline == request.canonical.deadline
    assert lowered.stream is False


def test_provider_request_builder_overrides_deadline_and_stream() -> None:
    route = make_route()
    request = make_request(route)
    builder = ProviderRequestBuilder(request.canonical, route)
    new_deadline = deadline_in(duration(5.0))

    lowered = builder.build(deadline=new_deadline, stream=True)

    assert lowered.deadline == new_deadline
    assert lowered.stream is True


def test_provider_request_builder_keeps_route_reference() -> None:
    route = make_route()
    request = make_request(route)
    builder = ProviderRequestBuilder(request.canonical, route)

    lowered = builder.build()

    assert lowered.route is route
    assert lowered.canonical is request.canonical


def test_provider_request_builder_accepts_replaced_canonical() -> None:
    route = make_route()
    request = make_request(route)
    canonical = replace(request.canonical, stream=True)
    builder = ProviderRequestBuilder(canonical, route)

    lowered = builder.build()

    assert lowered.canonical is canonical
    assert lowered.stream is True
