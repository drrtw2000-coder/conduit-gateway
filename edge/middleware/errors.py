from __future__ import annotations

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from edge.frontends.openai import OpenAIWireError
from kernel.errors import ClassifiedError, GatewayError


async def gateway_error_handler(request: Request, exc: GatewayError) -> JSONResponse:
    if request.url.path.startswith("/v1/"):
        return JSONResponse(
            status_code=exc.status,
            content={
                "error": {
                    "message": exc.detail,
                    "type": "invalid_request_error" if exc.status < 500 else "server_error",
                    "code": exc.cause.cls.value if exc.cause else "unknown",
                }
            },
        )
    return JSONResponse(status_code=exc.status, content={"error": {"message": exc.detail}})


async def classified_error_handler(request: Request, exc: ClassifiedError) -> JSONResponse:
    return JSONResponse(
        status_code=502,
        content={
            "error": {
                "message": str(exc),
                "type": "upstream_error",
                "code": exc.cls.value,
            }
        },
    )


async def openai_wire_error_handler(request: Request, exc: OpenAIWireError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status,
        content={"error": {"message": exc.message, "type": exc.type}},
    )


async def request_validation_error_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={"error": {"message": "Invalid request body", "type": "invalid_request_error"}},
    )
