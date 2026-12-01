"""Maps application errors to HTTP responses with a stable error `code`.

The status tells the caller whether retrying can help: 503 (with Retry-After)
means "temporarily unavailable, retry later"; 502 means the LLM could not give
a usable answer for this message; 409 means the request conflicts with an
earlier one and must not be retried as is.
"""

import math

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from learnwise.application.clients import LlmInvalidOutputError, LlmTransientError
from learnwise.application.errors import (
    ClassificationFailed,
    IdempotencyConflict,
    NoActivePrompt,
)
from learnwise.infrastructure.http_api.dtos import ErrorResponse

DEFAULT_RETRY_AFTER_SECONDS = 5


class ApiError(Exception):
    """Raised by routes for errors that belong to the HTTP layer (e.g. 404)."""

    def __init__(self, status_code: int, code: str, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.code = code
        self.detail = detail


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ApiError, _api_error)
    app.add_exception_handler(IdempotencyConflict, _idempotency_conflict)
    app.add_exception_handler(NoActivePrompt, _no_active_prompt)
    app.add_exception_handler(ClassificationFailed, _classification_failed)


def error_response(
    status_code: int, code: str, detail: str, headers: dict[str, str] | None = None
) -> JSONResponse:
    body = ErrorResponse(code=code, detail=detail).model_dump()
    return JSONResponse(status_code=status_code, content=body, headers=headers)


async def _api_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ApiError)
    return error_response(exc.status_code, exc.code, exc.detail)


async def _idempotency_conflict(request: Request, exc: Exception) -> JSONResponse:
    return error_response(status.HTTP_409_CONFLICT, "idempotency_conflict", str(exc))


async def _no_active_prompt(request: Request, exc: Exception) -> JSONResponse:
    return error_response(
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "no_active_prompt",
        str(exc),
        headers={"Retry-After": str(DEFAULT_RETRY_AFTER_SECONDS)},
    )


async def _classification_failed(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ClassificationFailed)
    cause = exc.cause
    if isinstance(cause, LlmTransientError):
        retry_after = (
            math.ceil(cause.retry_after) if cause.retry_after else DEFAULT_RETRY_AFTER_SECONDS
        )
        return error_response(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "llm_unavailable",
            str(exc),
            headers={"Retry-After": str(retry_after)},
        )
    if isinstance(cause, LlmInvalidOutputError):
        return error_response(status.HTTP_502_BAD_GATEWAY, "llm_invalid_output", str(exc))
    return error_response(status.HTTP_502_BAD_GATEWAY, "llm_rejected", str(exc))
