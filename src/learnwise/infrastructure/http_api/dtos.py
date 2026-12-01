"""Request and response models of the HTTP API.

Domain objects are never serialized directly: these models define the public
contract, so the domain can change without silently changing the API.
"""

from dataclasses import asdict
from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from learnwise.application.clients.llm import LlmCall
from learnwise.application.queries import ReviewTrace, UsageStats
from learnwise.application.services import review_outcome
from learnwise.domain import (
    Category,
    Review,
    ReviewItem,
    ReviewStage,
    ReviewStatus,
    Sample,
    Verdict,
)

MAX_MESSAGE_LENGTH = 2000
MAX_IDEMPOTENCY_KEY_LENGTH = 200


class ProcessRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"message": "Who won the Champions League final in 2024?"}]},
    )

    message: str = Field(min_length=1, max_length=MAX_MESSAGE_LENGTH)


class SampleResponse(BaseModel):
    sample_id: UUID
    category: Category
    prompt_version: int
    created_at: datetime

    @classmethod
    def from_domain(cls, sample: Sample) -> "SampleResponse":
        return cls(
            sample_id=sample.id,
            category=sample.output.category,
            prompt_version=sample.prompt_version.version,
            created_at=sample.created_at,
        )


class ReviewAccepted(BaseModel):
    review_id: UUID
    status: ReviewStatus
    stage: ReviewStage


class ReviewItemResponse(BaseModel):
    sample_id: UUID
    input: str
    output: Category
    prompt_version: int
    verdict: Verdict | None
    expected: Category | None
    rationale: str | None

    @classmethod
    def from_domain(cls, item: ReviewItem) -> "ReviewItemResponse":
        judgment = item.judgment
        return cls(
            sample_id=item.sample.id,
            input=item.sample.input,
            output=item.sample.output.category,
            prompt_version=item.sample.prompt_version.version,
            verdict=judgment.verdict if judgment else None,
            expected=judgment.expected.category if judgment else None,
            rationale=judgment.rationale if judgment else None,
        )


class ReviewResponse(BaseModel):
    review_id: UUID
    status: ReviewStatus
    stage: ReviewStage
    attempts: int
    created_at: datetime
    finished_at: datetime | None
    baseline_version: int | None
    candidate_version: int | None
    baseline_score: float | None
    candidate_score: float | None
    promoted: bool | None
    reason: str | None
    error: str | None
    items: list[ReviewItemResponse]
    evaluation_sample_ids: list[UUID]

    @classmethod
    def from_domain(cls, review: Review) -> "ReviewResponse":
        return cls(
            review_id=review.id,
            status=review.status,
            stage=review.stage,
            attempts=review.attempts,
            created_at=review.created_at,
            finished_at=review.finished_at,
            baseline_version=review.baseline_version,
            candidate_version=review.candidate_version,
            baseline_score=review.baseline_score,
            candidate_score=review.candidate_score,
            promoted=review.promoted,
            reason=review.reason,
            error=review.error,
            items=[ReviewItemResponse.from_domain(item) for item in review.items],
            evaluation_sample_ids=[item.sample.id for item in review.evaluation_items],
        )


class ErrorResponse(BaseModel):
    """Every error body: a stable `code` callers can branch on, and a readable detail."""

    code: str
    detail: str


# --- observability ----------------------------------------------------------


class LlmCallResponse(BaseModel):
    at: datetime
    purpose: str
    model: str
    outcome: str
    latency_ms: float
    input_tokens: int | None
    output_tokens: int | None
    stage: str | None
    request_id: str | None
    error: str | None

    @classmethod
    def from_call(cls, call: LlmCall) -> "LlmCallResponse":
        return cls(
            at=call.at,
            purpose=call.purpose.value,
            model=call.model,
            outcome=call.outcome.value,
            latency_ms=call.latency_ms,
            input_tokens=call.input_tokens,
            output_tokens=call.output_tokens,
            stage=call.stage,
            request_id=call.request_id,
            error=call.error,
        )


class PromptChange(BaseModel):
    """The prompt change a review proposed: from baseline to candidate."""

    baseline_version: int
    candidate_version: int
    candidate_status: str
    reason: str
    baseline_instructions: str
    candidate_instructions: str
    diff: str


class Evaluation(BaseModel):
    sample_ids: list[UUID]
    baseline_score: float | None
    candidate_score: float | None


class Decision(BaseModel):
    outcome: str | None
    promoted: bool | None
    reason: str | None
    error: str | None


class ReviewTraceResponse(BaseModel):
    review_id: UUID
    status: ReviewStatus
    stage: ReviewStage
    attempts: int
    created_at: datetime
    finished_at: datetime | None
    samples_reviewed: list[ReviewItemResponse]
    prompt_change: PromptChange | None
    evaluation: Evaluation | None
    decision: Decision
    llm_calls: list[LlmCallResponse]

    @classmethod
    def from_trace(cls, trace: ReviewTrace) -> "ReviewTraceResponse":
        review = trace.review
        change = None
        if trace.baseline and trace.candidate:
            change = PromptChange(
                baseline_version=trace.baseline.version,
                candidate_version=trace.candidate.version,
                candidate_status=trace.candidate.status.value,
                reason=trace.candidate.reason,
                baseline_instructions=trace.baseline.instructions,
                candidate_instructions=trace.candidate.instructions,
                diff=trace.prompt_diff or "",
            )
        evaluation = None
        if review.evaluation_items:
            evaluation = Evaluation(
                sample_ids=[item.sample.id for item in review.evaluation_items],
                baseline_score=review.baseline_score,
                candidate_score=review.candidate_score,
            )
        outcome = review_outcome(review)
        return cls(
            review_id=review.id,
            status=review.status,
            stage=review.stage,
            attempts=review.attempts,
            created_at=review.created_at,
            finished_at=review.finished_at,
            samples_reviewed=[ReviewItemResponse.from_domain(item) for item in review.items],
            prompt_change=change,
            evaluation=evaluation,
            decision=Decision(
                outcome=outcome.value if outcome else None,
                promoted=review.promoted,
                reason=review.reason,
                error=review.error,
            ),
            llm_calls=[LlmCallResponse.from_call(call) for call in trace.llm_calls],
        )


class LlmUsageResponse(BaseModel):
    purpose: str
    model: str
    calls: int
    outcomes: dict[str, int]
    error_rate: float
    latency_p50_ms: float
    latency_p95_ms: float
    input_tokens: int
    output_tokens: int


class StatsResponse(BaseModel):
    window_start: datetime
    window_end: datetime
    active_prompt_version: int | None
    llm: list[LlmUsageResponse]

    @classmethod
    def from_stats(cls, stats: UsageStats) -> "StatsResponse":
        return cls(
            window_start=stats.window_start,
            window_end=stats.window_end,
            active_prompt_version=stats.active_prompt_version,
            llm=[LlmUsageResponse(**asdict(usage)) for usage in stats.llm],
        )
