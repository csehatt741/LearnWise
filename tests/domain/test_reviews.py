from datetime import UTC, datetime
from uuid import uuid4

import pytest

from learnwise.domain import (
    Category,
    Classification,
    DomainError,
    InvalidStateTransition,
    Judgment,
    Review,
    ReviewStatus,
    Verdict,
)

NOW = datetime(2026, 12, 1, tzinfo=UTC)
MATCH = Classification(Category.MATCH_RESULT)
OTHER = Classification(Category.OTHER)


def running_review() -> Review:
    review = Review(id=uuid4(), created_at=NOW)
    review.start(baseline_version=1, sample_ids=[uuid4()])
    return review


def test_new_review_is_queued() -> None:
    assert Review(id=uuid4(), created_at=NOW).status is ReviewStatus.QUEUED


def test_start_records_baseline_and_samples() -> None:
    review = Review(id=uuid4(), created_at=NOW)
    ids = [uuid4(), uuid4()]
    review.start(baseline_version=3, sample_ids=ids)
    assert review.status is ReviewStatus.RUNNING
    assert review.baseline_version == 3
    assert review.sample_ids == ids


def test_complete_with_promotion() -> None:
    review = running_review()
    review.candidate_version = 2
    review.complete(promoted=True, reason="not worse", now=NOW)
    assert review.status is ReviewStatus.COMPLETED
    assert review.promoted is True
    assert review.finished_at == NOW


def test_cannot_promote_without_candidate() -> None:
    with pytest.raises(DomainError):
        running_review().complete(promoted=True, reason="x", now=NOW)


def test_fail_records_error() -> None:
    review = running_review()
    review.fail("judge timed out", now=NOW)
    assert review.status is ReviewStatus.FAILED
    assert review.error == "judge timed out"
    assert review.finished_at == NOW


@pytest.mark.parametrize("action", ["complete", "fail"])
def test_queued_review_cannot_finish(action: str) -> None:
    review = Review(id=uuid4(), created_at=NOW)
    with pytest.raises(InvalidStateTransition):
        if action == "complete":
            review.complete(promoted=False, reason="x", now=NOW)
        else:
            review.fail("x", now=NOW)


@pytest.mark.parametrize("finish", ["complete", "fail"])
def test_finished_review_is_terminal(finish: str) -> None:
    review = running_review()
    if finish == "complete":
        review.complete(promoted=False, reason="no errors", now=NOW)
    else:
        review.fail("boom", now=NOW)
    with pytest.raises(InvalidStateTransition):
        review.start(baseline_version=1, sample_ids=[])
    with pytest.raises(InvalidStateTransition):
        review.complete(promoted=False, reason="again", now=NOW)
    with pytest.raises(InvalidStateTransition):
        review.fail("again", now=NOW)


def test_running_review_cannot_start_again() -> None:
    with pytest.raises(InvalidStateTransition):
        running_review().start(baseline_version=1, sample_ids=[])


def test_errors_returns_incorrect_judgments() -> None:
    review = running_review()
    wrong = Judgment(uuid4(), Verdict.INCORRECT, MATCH, "asks who won")
    review.judgments = [Judgment(uuid4(), Verdict.CORRECT, OTHER, "ok"), wrong]
    assert review.errors() == [wrong]
