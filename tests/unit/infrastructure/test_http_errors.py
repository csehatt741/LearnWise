"""Application errors map to the right HTTP status, error code and Retry-After;
an HTTP API dependency the host did not bind fails loudly."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from learnwise.application.clients import (
    LlmInvalidOutputError,
    LlmPermanentError,
    LlmTransientError,
)
from learnwise.application.errors import (
    ClassificationFailed,
    IdempotencyConflict,
    NoActivePrompt,
)
from learnwise.infrastructure.http_api import router
from learnwise.infrastructure.http_api.errors import ApiError, install_error_handlers


def client_raising(error: Exception) -> TestClient:
    app = FastAPI()
    install_error_handlers(app)

    @app.get("/boom")
    async def boom() -> None:
        raise error

    return TestClient(app)


@pytest.mark.parametrize(
    ("error", "status", "code", "retry_after"),
    [
        (IdempotencyConflict("k1"), 409, "idempotency_conflict", None),
        (NoActivePrompt(), 503, "no_active_prompt", "5"),
        (ClassificationFailed(LlmTransientError("429", retry_after=2.5)), 503, "llm_unavailable", "3"),
        (ClassificationFailed(LlmTransientError("timeout")), 503, "llm_unavailable", "5"),
        (ClassificationFailed(LlmInvalidOutputError("bad json")), 502, "llm_invalid_output", None),
        (ClassificationFailed(LlmPermanentError("400")), 502, "llm_rejected", None),
        (ApiError(404, "review_not_found", "review x not found"), 404, "review_not_found", None),
    ],
)
def test_error_mapping(error: Exception, status: int, code: str, retry_after: str | None) -> None:
    response = client_raising(error).get("/boom")
    assert response.status_code == status
    assert response.json()["code"] == code
    assert response.json()["detail"]
    assert response.headers.get("Retry-After") == retry_after


def test_unbound_dependencies_fail_loudly() -> None:
    app = FastAPI()
    app.include_router(router)
    with pytest.raises(RuntimeError, match="not bound by the host"):
        TestClient(app).post("/process", json={"message": "Who won?"})
