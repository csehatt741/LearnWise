from typing import Annotated

from fastapi import APIRouter, Header

from learnwise.infrastructure.http_api.dependencies import ProcessMessageServiceDep
from learnwise.infrastructure.http_api.dtos import (
    MAX_IDEMPOTENCY_KEY_LENGTH,
    ErrorResponse,
    ProcessRequest,
    SampleResponse,
)

router = APIRouter(tags=["process"])


@router.post(
    "/process",
    responses={
        409: {"model": ErrorResponse, "description": "Idempotency key reused for another message"},
        502: {"model": ErrorResponse, "description": "The LLM gave no usable answer"},
        503: {"model": ErrorResponse, "description": "Temporarily unavailable; see Retry-After"},
    },
)
async def process(
    body: ProcessRequest,
    service: ProcessMessageServiceDep,
    idempotency_key: Annotated[
        str | None,
        Header(
            alias="Idempotency-Key",
            min_length=1,
            max_length=MAX_IDEMPOTENCY_KEY_LENGTH,
            description="Send the same key when retrying, to get the original result back.",
        ),
    ] = None,
) -> SampleResponse:
    """Classify a football question into a validated category and store it as a sample."""
    sample = await service.process_message(body.message, idempotency_key=idempotency_key)
    return SampleResponse.from_domain(sample)
