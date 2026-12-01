"""Prometheus metrics for HTTP traffic, LLM usage and review outcomes.

Each app gets its own registry (no global state), served at GET /metrics.
LLM and review metrics are collected by decorators around the call log and the
review repository, so the application layer knows nothing about Prometheus.
"""

from datetime import datetime
from uuid import UUID

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

from learnwise.application.clients.llm import LlmCall, LlmCallLog
from learnwise.application.services import review_outcome
from learnwise.domain import Review, ReviewItem, ReviewRepository

_LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120)


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.http_requests = Counter(
            "learnwise_http_requests",
            "HTTP requests handled.",
            ["method", "route", "status"],
            registry=self.registry,
        )
        self.http_duration = Histogram(
            "learnwise_http_request_duration_seconds",
            "Time to handle an HTTP request.",
            ["method", "route"],
            buckets=_LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.llm_calls = Counter(
            "learnwise_llm_calls",
            "LLM call attempts (each retry counts).",
            ["purpose", "model", "outcome"],
            registry=self.registry,
        )
        self.llm_duration = Histogram(
            "learnwise_llm_call_duration_seconds",
            "Time per LLM call attempt.",
            ["purpose", "model"],
            buckets=_LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.llm_tokens = Counter(
            "learnwise_llm_tokens",
            "Tokens sent to (input) and produced by (output) the LLM.",
            ["purpose", "model", "direction"],
            registry=self.registry,
        )
        self.reviews_finished = Counter(
            "learnwise_reviews_finished",
            "Reviews that finished, by outcome.",
            ["outcome"],
            registry=self.registry,
        )

    def observe_http(self, method: str, route: str, status: int, seconds: float) -> None:
        self.http_requests.labels(method, route, str(status)).inc()
        self.http_duration.labels(method, route).observe(seconds)

    def observe_llm_call(self, call: LlmCall) -> None:
        labels = (call.purpose.value, call.model)
        self.llm_calls.labels(*labels, call.outcome.value).inc()
        self.llm_duration.labels(*labels).observe(call.latency_ms / 1000)
        if call.input_tokens:
            self.llm_tokens.labels(*labels, "input").inc(call.input_tokens)
        if call.output_tokens:
            self.llm_tokens.labels(*labels, "output").inc(call.output_tokens)

    def exposition(self) -> bytes:
        return generate_latest(self.registry)


class MeteredLlmCallLog:
    """Records each LLM call in the wrapped log and in the metrics."""

    def __init__(self, inner: LlmCallLog, metrics: Metrics) -> None:
        self._inner = inner
        self._metrics = metrics

    async def record(self, call: LlmCall) -> None:
        self._metrics.observe_llm_call(call)
        await self._inner.record(call)

    async def for_review(self, review_id: UUID) -> list[LlmCall]:
        return await self._inner.for_review(review_id)

    async def for_request(self, request_id: str) -> list[LlmCall]:
        return await self._inner.for_request(request_id)

    async def since(self, at: datetime) -> list[LlmCall]:
        return await self._inner.since(at)


class MeteredReviewRepository:
    """Counts each review once, when it is saved finished (a finished review
    is never saved again)."""

    def __init__(self, inner: ReviewRepository, metrics: Metrics) -> None:
        self._inner = inner
        self._metrics = metrics

    async def add(self, review: Review) -> None:
        await self._inner.add(review)

    async def save(self, review: Review) -> None:
        await self._inner.save(review)
        outcome = review_outcome(review)
        if outcome is not None:
            self._metrics.reviews_finished.labels(outcome.value).inc()

    async def get(self, review_id: UUID) -> Review | None:
        return await self._inner.get(review_id)

    async def list_unfinished(self) -> list[Review]:
        return await self._inner.list_unfinished()

    async def list_earlier_items(self, exclude_review_id: UUID, limit: int) -> list[ReviewItem]:
        return await self._inner.list_earlier_items(exclude_review_id, limit)
