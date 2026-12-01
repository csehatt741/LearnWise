"""FastAPI dependency providers. Routes declare what they need, e.g.

    async def process(service: ProcessMessageServiceDep) -> ...

and receive the application-wide instance from the container; nothing is
constructed per request. `bind_http_api` binds the HTTP API's placeholders
(`learnwise.infrastructure.http_api.dependencies`) to these providers.
"""

from typing import Annotated

from fastapi import Depends, FastAPI, Request

from learnwise.app_host.container import Container
from learnwise.application.queries import ReviewTraceQuery, UsageStatsQuery
from learnwise.application.services import ProcessMessageService, ReviewService
from learnwise.domain import ReviewRepository, SampleRepository
from learnwise.infrastructure.http_api import dependencies as http_api
from learnwise.infrastructure.observability import Metrics


def get_container(request: Request) -> Container:
    return request.app.state.container


ContainerDep = Annotated[Container, Depends(get_container)]


def get_process_message_service(container: ContainerDep) -> ProcessMessageService:
    return container.process_message_service


def get_review_service(container: ContainerDep) -> ReviewService:
    return container.review_service


def get_reviews_repository(container: ContainerDep) -> ReviewRepository:
    return container.reviews_repository


def get_samples_repository(container: ContainerDep) -> SampleRepository:
    return container.samples_repository


ProcessMessageServiceDep = Annotated[ProcessMessageService, Depends(get_process_message_service)]
ReviewServiceDep = Annotated[ReviewService, Depends(get_review_service)]
ReviewRepositoryDep = Annotated[ReviewRepository, Depends(get_reviews_repository)]
SampleRepositoryDep = Annotated[SampleRepository, Depends(get_samples_repository)]


def get_review_trace_query(container: ContainerDep) -> ReviewTraceQuery:
    return container.review_trace_query


def get_usage_stats_query(container: ContainerDep) -> UsageStatsQuery:
    return container.usage_stats_query


def get_metrics(container: ContainerDep) -> Metrics:
    return container.metrics


def bind_http_api(app: FastAPI) -> None:
    """Make the HTTP API's dependencies resolve to the container's instances."""
    app.dependency_overrides.update(
        {
            http_api.process_message_service: get_process_message_service,
            http_api.review_service: get_review_service,
            http_api.reviews_repository: get_reviews_repository,
            http_api.review_trace_query: get_review_trace_query,
            http_api.usage_stats_query: get_usage_stats_query,
            http_api.metrics: get_metrics,
        }
    )
