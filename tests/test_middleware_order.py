"""Locks the CORS-outer-to-Admission invariant so a future middleware reorder
fails at test time, not as a silent 401-on-preflight in prod."""

from fastapi.middleware.cors import CORSMiddleware

from edge.app import create_app
from edge.middleware.admission import AdmissionMiddleware


def test_cors_is_outer_to_admission():
    app = create_app()
    classes = [m.cls for m in app.user_middleware]
    assert CORSMiddleware in classes
    assert AdmissionMiddleware in classes
    # Outer == lower index (Starlette insert(0); reversed() wraps).
    assert classes.index(CORSMiddleware) < classes.index(AdmissionMiddleware)


def test_request_id_is_outermost():
    # Documents the real runtime order post-4.3 (RequestID added last => index 0).
    from edge.app import RequestIDASGIMiddleware

    app = create_app()
    assert app.user_middleware[0].cls is RequestIDASGIMiddleware
