from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import StrEnum
from uuid import UUID

from learnwise.domain.errors import DomainError, InvalidStateTransition
from learnwise.domain.model.classification import Classification
from learnwise.domain.model.samples import Sample


class Verdict(StrEnum):
    CORRECT = "correct"
    INCORRECT = "incorrect"


@dataclass(frozen=True, slots=True)
class Judgment:
    """The judge's assessment of a sample; `expected` is the judge's answer."""

    verdict: Verdict
    expected: Classification
    rationale: str


@dataclass(frozen=True, slots=True)
class ReviewItem:
    """One sample in a review, with the judge's verdict once it has one."""

    sample: Sample
    judgment: Judgment | None = None

    @property
    def is_judged(self) -> bool:
        return self.judgment is not None

    @property
    def is_error(self) -> bool:
        return self.judgment is not None and self.judgment.verdict is Verdict.INCORRECT


class ReviewStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class ReviewStage(StrEnum):
    """The next step of the review workflow; each runs as a separate job."""

    START = "start"
    JUDGE = "judge"
    PROPOSE = "propose"
    EVALUATE = "evaluate"
    DECIDE = "decide"
    DONE = "done"


@dataclass(slots=True)
class Review:
    """One run of the improvement loop: which samples were judged, which
    candidate prompt was proposed, how both prompts scored, and the decision.

    `items` is this review's batch, one per sample. `evaluation_items` are judged
    items from earlier reviews that both prompts were scored against; each holds
    the sample and the expected answer, so the scores can be reproduced.

    A review is worked on in stages (`stage` is the next one to run), saved
    after each, so it can resume after a crash; `attempts` counts how many
    times it was (re)started.
    """

    id: UUID
    created_at: datetime
    status: ReviewStatus = ReviewStatus.QUEUED
    stage: ReviewStage = ReviewStage.START
    attempts: int = 0
    baseline_version: int | None = None
    items: list[ReviewItem] = field(default_factory=list)
    candidate_version: int | None = None
    evaluation_items: list[ReviewItem] = field(default_factory=list)
    baseline_score: float | None = None
    candidate_score: float | None = None
    promoted: bool | None = None
    reason: str | None = None
    error: str | None = None
    finished_at: datetime | None = None

    def start(self, baseline_version: int, samples: list[Sample]) -> None:
        self._require(ReviewStatus.QUEUED, ReviewStatus.RUNNING)
        self.status = ReviewStatus.RUNNING
        self.stage = ReviewStage.JUDGE
        self.attempts = 1
        self.baseline_version = baseline_version
        self.items = [ReviewItem(sample) for sample in samples]

    def resume(self) -> None:
        """Pick up a review that was interrupted (e.g. by a crash)."""
        self._require_running("resume")
        self.attempts += 1

    def record_judgment(self, sample_id: UUID, judgment: Judgment) -> None:
        """Record the judge's verdict on one sample of the batch; a repeat is ignored."""
        self._require_stage(ReviewStage.JUDGE, "record a judgment")
        for index, item in enumerate(self.items):
            if item.sample.id == sample_id:
                if not item.is_judged:
                    self.items[index] = replace(item, judgment=judgment)
                return
        raise DomainError(f"sample {sample_id} is not part of review {self.id}")

    def pending_items(self) -> list[ReviewItem]:
        """Items not judged yet, in review order."""
        return [item for item in self.items if not item.is_judged]

    def judged_items(self) -> list[ReviewItem]:
        return [item for item in self.items if item.is_judged]

    def errors(self) -> list[ReviewItem]:
        """Items the judge found the classifier got wrong."""
        return [item for item in self.items if item.is_error]

    def finish_judging(self) -> None:
        """All samples are judged and errors were found: a candidate is next."""
        self._require_stage(ReviewStage.JUDGE, "finish judging")
        if self.pending_items():
            raise DomainError("cannot finish judging while samples are pending")
        if not self.errors():
            raise DomainError("cannot propose a candidate when no errors were found")
        self.stage = ReviewStage.PROPOSE

    def attach_candidate(self, version: int) -> None:
        self._require_stage(ReviewStage.PROPOSE, "attach a candidate")
        self.candidate_version = version
        self.stage = ReviewStage.EVALUATE

    def record_evaluation(
        self, items: list[ReviewItem], baseline_score: float, candidate_score: float
    ) -> None:
        self._require_stage(ReviewStage.EVALUATE, "record an evaluation")
        if self.candidate_version is None:
            raise DomainError("cannot record an evaluation without a candidate")
        if not all(item.is_judged for item in items):
            raise DomainError("evaluation needs judged items (they hold the expected answers)")
        own = {item.sample.id for item in self.items}
        if any(item.sample.id in own for item in items):
            raise DomainError("evaluation must use earlier samples, not this review's batch")
        self.evaluation_items = list(items)
        self.baseline_score = baseline_score
        self.candidate_score = candidate_score
        self.stage = ReviewStage.DECIDE

    def complete(self, promoted: bool, reason: str, now: datetime) -> None:
        self._require(ReviewStatus.RUNNING, ReviewStatus.COMPLETED)
        if promoted and self.candidate_version is None:
            raise DomainError("cannot promote without a candidate version")
        self.status = ReviewStatus.COMPLETED
        self.stage = ReviewStage.DONE
        self.promoted = promoted
        self.reason = reason
        self.finished_at = now

    def fail(self, error: str, now: datetime) -> None:
        """Give up on the review. A queued review can fail too (it could not start)."""
        if self.status not in (ReviewStatus.QUEUED, ReviewStatus.RUNNING):
            raise InvalidStateTransition(
                f"review {self.id}: cannot go from {self.status} to {ReviewStatus.FAILED}"
            )
        self.status = ReviewStatus.FAILED
        self.stage = ReviewStage.DONE
        self.error = error
        self.finished_at = now

    @property
    def is_finished(self) -> bool:
        return self.status in (ReviewStatus.COMPLETED, ReviewStatus.FAILED)

    def _require(self, current: ReviewStatus, target: ReviewStatus) -> None:
        if self.status is not current:
            raise InvalidStateTransition(
                f"review {self.id}: cannot go from {self.status} to {target}"
            )

    def _require_running(self, action: str) -> None:
        if self.status is not ReviewStatus.RUNNING:
            raise InvalidStateTransition(f"review {self.id}: cannot {action} while {self.status}")

    def _require_stage(self, stage: ReviewStage, action: str) -> None:
        self._require_running(action)
        if self.stage is not stage:
            raise InvalidStateTransition(
                f"review {self.id}: cannot {action} in stage {self.stage} (needs {stage})"
            )
