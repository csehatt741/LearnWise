from datetime import timedelta
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, Response, status
from prometheus_client import CONTENT_TYPE_LATEST

from learnwise.infrastructure.http_api.dependencies import (
    MetricsDep,
    ReviewTraceQueryDep,
    UsageStatsQueryDep,
)
from learnwise.infrastructure.http_api.dtos import (
    ErrorResponse,
    ReviewTraceResponse,
    StatsResponse,
)
from learnwise.infrastructure.http_api.errors import ApiError

router = APIRouter(tags=["observability"])


@router.get("/metrics", response_class=Response)
async def metrics(registry: MetricsDep) -> Response:
    """Prometheus metrics: HTTP traffic, LLM calls (count, latency, tokens) and
    review outcomes, since the process started."""
    return Response(content=registry.exposition(), media_type=CONTENT_TYPE_LATEST)


@router.get("/stats")
async def stats(
    query: UsageStatsQueryDep,
    window_minutes: Annotated[int, Query(ge=1, le=7 * 24 * 60)] = 60,
) -> StatsResponse:
    """LLM usage over the last `window_minutes`, from the persisted call log
    (survives restarts): calls, outcomes, error rate, p50/p95 latency and tokens
    per purpose and model, and the active prompt version."""
    return StatsResponse.from_stats(await query.get(timedelta(minutes=window_minutes)))


@router.get(
    "/reviews/{review_id}/trace",
    responses={404: {"model": ErrorResponse, "description": "No review with this id"}},
)
async def review_trace(review_id: UUID, query: ReviewTraceQueryDep) -> ReviewTraceResponse:
    """Everything one review did: the samples it judged (with verdicts), the
    prompt change it proposed (with a diff), the evaluation, the promote or
    reject decision, and every LLM call it made."""
    trace = await query.get(review_id)
    if trace is None:
        raise ApiError(status.HTTP_404_NOT_FOUND, "review_not_found", f"review {review_id} not found")
    return ReviewTraceResponse.from_trace(trace)
