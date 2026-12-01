"""What the HTTP API needs, declared as FastAPI dependencies.

The API cannot import the host (the composition root sits above
infrastructure), so these are placeholders: the host binds each one to its own
provider with `app.dependency_overrides` (see `learnwise.app_host.dependencies`).
An unbound placeholder fails loudly instead of building anything itself.
"""

from typing import Annotated

from fastapi import Depends

from learnwise.application.queries import ReviewTraceQuery, UsageStatsQuery
from learnwise.application.services import ProcessMessageService, ReviewService
from learnwise.domain import ReviewRepository
from learnwise.infrastructure.observability import Metrics


def _unbound(name: str) -> RuntimeError:
    return RuntimeError(f"HTTP API dependency {name!r} is not bound by the host")


def process_message_service() -> ProcessMessageService:
    raise _unbound("process_message_service")


def review_service() -> ReviewService:
    raise _unbound("review_service")


def reviews_repository() -> ReviewRepository:
    raise _unbound("reviews_repository")


def review_trace_query() -> ReviewTraceQuery:
    raise _unbound("review_trace_query")


def usage_stats_query() -> UsageStatsQuery:
    raise _unbound("usage_stats_query")


def metrics() -> Metrics:
    raise _unbound("metrics")


ProcessMessageServiceDep = Annotated[ProcessMessageService, Depends(process_message_service)]
ReviewServiceDep = Annotated[ReviewService, Depends(review_service)]
ReviewRepositoryDep = Annotated[ReviewRepository, Depends(reviews_repository)]
ReviewTraceQueryDep = Annotated[ReviewTraceQuery, Depends(review_trace_query)]
UsageStatsQueryDep = Annotated[UsageStatsQuery, Depends(usage_stats_query)]
MetricsDep = Annotated[Metrics, Depends(metrics)]
