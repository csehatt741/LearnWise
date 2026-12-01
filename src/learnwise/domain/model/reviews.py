from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from uuid import UUID

from learnwise.domain.errors import DomainError, InvalidStateTransition
from learnwise.domain.model.classification import Classification


class Verdict(StrEnum):
    CORRECT = "correct"
    INCORRECT = "incorrect"


@dataclass(frozen=True, slots=True)
class Judgment:
    """The judge's assessment of one sample; `expected` is the judge's answer."""

    sample_id: UUID
    verdict: Verdict
    expected: Classification
    rationale: str


class ReviewStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(slots=True)
class Review:
    """One run of the improvement loop: which samples were judged, which
    candidate prompt was proposed, how both prompts scored, and the decision."""

    id: UUID
    created_at: datetime
    status: ReviewStatus = ReviewStatus.QUEUED
    baseline_version: int | None = None
    sample_ids: list[UUID] = field(default_factory=list)
    judgments: list[Judgment] = field(default_factory=list)
    candidate_version: int | None = None
    baseline_score: float | None = None
    candidate_score: float | None = None
    promoted: bool | None = None
    reason: str | None = None
    error: str | None = None
    finished_at: datetime | None = None

    def start(self, baseline_version: int, sample_ids: list[UUID]) -> None:
        self._require(ReviewStatus.QUEUED, ReviewStatus.RUNNING)
        self.status = ReviewStatus.RUNNING
        self.baseline_version = baseline_version
        self.sample_ids = list(sample_ids)

    def complete(self, promoted: bool, reason: str, now: datetime) -> None:
        self._require(ReviewStatus.RUNNING, ReviewStatus.COMPLETED)
        if promoted and self.candidate_version is None:
            raise DomainError("cannot promote without a candidate version")
        self.status = ReviewStatus.COMPLETED
        self.promoted = promoted
        self.reason = reason
        self.finished_at = now

    def fail(self, error: str, now: datetime) -> None:
        self._require(ReviewStatus.RUNNING, ReviewStatus.FAILED)
        self.status = ReviewStatus.FAILED
        self.error = error
        self.finished_at = now

    def errors(self) -> list[Judgment]:
        return [j for j in self.judgments if j.verdict is Verdict.INCORRECT]

    def _require(self, current: ReviewStatus, target: ReviewStatus) -> None:
        if self.status is not current:
            raise InvalidStateTransition(
                f"review {self.id}: cannot go from {self.status} to {target}"
            )
