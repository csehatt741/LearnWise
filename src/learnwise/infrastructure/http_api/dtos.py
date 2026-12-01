"""Request and response models of the HTTP API.

Domain objects are never serialized directly: these models define the public
contract, so the domain can change without silently changing the API.
"""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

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
