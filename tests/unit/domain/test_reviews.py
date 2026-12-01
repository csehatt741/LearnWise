from datetime import UTC, datetime
from uuid import uuid4

import pytest

from learnwise.domain import (
    Category,
    Classification,
    DomainError,
    InvalidStateTransition,
    Judgment,
    PromptStatus,
    PromptVersion,
    Review,
    ReviewItem,
    ReviewStage,
    ReviewStatus,
    Sample,
    Verdict,
)

NOW = datetime(2026, 12, 1, tzinfo=UTC)
MATCH = Classification(Category.MATCH_RESULT)
OTHER = Classification(Category.OTHER)


PROMPT = PromptVersion(
    id=uuid4(),
    version=1,
    instructions="Classify football questions.",
    parent_version=None,
    reason="seed",
    review=None,
    status=PromptStatus.ACTIVE,
    created_at=NOW,
)


def sample(message: str = "Who won the 2024 final?") -> Sample:
    return Sample(id=uuid4(), input=message, output=OTHER, prompt_version=PROMPT, created_at=NOW)


def running_review() -> Review:
    review = Review(id=uuid4(), created_at=NOW)
    review.start(baseline_version=1, samples=[sample()])
    return review


def test_new_review_is_queued() -> None:
    assert Review(id=uuid4(), created_at=NOW).status is ReviewStatus.QUEUED


def test_start_records_baseline_and_samples() -> None:
    review = Review(id=uuid4(), created_at=NOW)
    samples = [sample(), sample()]
    review.start(baseline_version=3, samples=samples)
    assert review.status is ReviewStatus.RUNNING
    assert review.baseline_version == 3
    assert review.items == [ReviewItem(s) for s in samples]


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


def test_queued_review_cannot_complete() -> None:
    review = Review(id=uuid4(), created_at=NOW)
    with pytest.raises(InvalidStateTransition):
        review.complete(promoted=False, reason="x", now=NOW)


def test_queued_review_can_fail_when_it_cannot_start() -> None:
    review = Review(id=uuid4(), created_at=NOW)
    review.fail("no active prompt version", now=NOW)
    assert review.status is ReviewStatus.FAILED
    assert review.is_finished


@pytest.mark.parametrize("finish", ["complete", "fail"])
def test_finished_review_is_terminal(finish: str) -> None:
    review = running_review()
    if finish == "complete":
        review.complete(promoted=False, reason="no errors", now=NOW)
    else:
        review.fail("boom", now=NOW)
    with pytest.raises(InvalidStateTransition):
        review.start(baseline_version=1, samples=[])
    with pytest.raises(InvalidStateTransition):
        review.complete(promoted=False, reason="again", now=NOW)
    with pytest.raises(InvalidStateTransition):
        review.fail("again", now=NOW)


def test_running_review_cannot_start_again() -> None:
    with pytest.raises(InvalidStateTransition):
        running_review().start(baseline_version=1, samples=[])


def judgment(verdict: Verdict = Verdict.CORRECT) -> Judgment:
    return Judgment(verdict, MATCH, "because")


def judged(s: Sample, verdict: Verdict = Verdict.CORRECT) -> ReviewItem:
    return ReviewItem(s, judgment(verdict))


def test_start_creates_one_unjudged_item_per_sample() -> None:
    a, b = sample(), sample()
    review = Review(id=uuid4(), created_at=NOW)
    review.start(baseline_version=1, samples=[a, b])
    assert [i.sample for i in review.items] == [a, b]
    assert review.pending_items() == review.items
    assert review.judged_items() == []


def test_start_counts_the_first_attempt_and_resume_counts_more() -> None:
    review = running_review()
    assert review.attempts == 1
    review.resume()
    review.resume()
    assert review.attempts == 3


@pytest.mark.parametrize("finish", ["queued", "complete", "fail"])
def test_only_a_running_review_can_resume(finish: str) -> None:
    review = Review(id=uuid4(), created_at=NOW)
    if finish != "queued":
        review.start(baseline_version=1, samples=[])
        if finish == "complete":
            review.complete(promoted=False, reason="x", now=NOW)
        else:
            review.fail("x", now=NOW)
    with pytest.raises(InvalidStateTransition):
        review.resume()


def test_record_judgment_fills_in_the_item() -> None:
    a, b = sample(), sample()
    review = Review(id=uuid4(), created_at=NOW)
    review.start(baseline_version=1, samples=[a, b])

    review.record_judgment(a.id, judgment())
    assert review.items[0] == ReviewItem(a, judgment())
    assert review.pending_items() == [ReviewItem(b)]
    assert review.judged_items() == [ReviewItem(a, judgment())]


def test_recording_the_same_sample_twice_keeps_the_first_judgment() -> None:
    a = sample()
    review = Review(id=uuid4(), created_at=NOW)
    review.start(baseline_version=1, samples=[a])
    review.record_judgment(a.id, judgment(Verdict.INCORRECT))
    review.record_judgment(a.id, judgment(Verdict.CORRECT))
    assert review.items == [ReviewItem(a, judgment(Verdict.INCORRECT))]


def test_errors_returns_items_judged_incorrect() -> None:
    a, b, c = sample(), sample(), sample()
    review = Review(id=uuid4(), created_at=NOW)
    review.start(baseline_version=1, samples=[a, b, c])
    review.record_judgment(a.id, judgment(Verdict.CORRECT))
    review.record_judgment(b.id, judgment(Verdict.INCORRECT))
    # c not judged yet: neither pending errors nor correct
    assert review.errors() == [judged(b, Verdict.INCORRECT)]


def test_cannot_judge_a_sample_outside_the_review() -> None:
    with pytest.raises(DomainError):
        running_review().record_judgment(uuid4(), judgment())


def test_cannot_judge_unless_running() -> None:
    review = Review(id=uuid4(), created_at=NOW)
    with pytest.raises(InvalidStateTransition):
        review.record_judgment(uuid4(), judgment())


def test_finish_judging_requires_all_samples_judged() -> None:
    a, b = sample(), sample()
    review = Review(id=uuid4(), created_at=NOW)
    review.start(baseline_version=1, samples=[a, b])
    review.record_judgment(a.id, judgment(Verdict.INCORRECT))
    with pytest.raises(DomainError, match="pending"):
        review.finish_judging()  # b is still pending

    review.record_judgment(b.id, judgment())
    review.finish_judging()
    assert review.stage is ReviewStage.PROPOSE


def test_finish_judging_requires_errors() -> None:
    a = sample()
    review = Review(id=uuid4(), created_at=NOW)
    review.start(baseline_version=1, samples=[a])
    review.record_judgment(a.id, judgment(Verdict.CORRECT))
    with pytest.raises(DomainError, match="no errors"):
        review.finish_judging()


def test_attach_candidate_only_after_judging_is_finished() -> None:
    a = sample()
    review = Review(id=uuid4(), created_at=NOW)
    review.start(baseline_version=1, samples=[a])
    review.record_judgment(a.id, judgment(Verdict.INCORRECT))
    with pytest.raises(InvalidStateTransition, match="stage judge"):
        review.attach_candidate(2)

    review.finish_judging()
    review.attach_candidate(2)
    assert (review.candidate_version, review.stage) == (2, ReviewStage.EVALUATE)


def test_record_evaluation_requires_the_evaluate_stage() -> None:
    with pytest.raises(InvalidStateTransition):
        running_review().record_evaluation([judged(sample())], 0.5, 0.6)


def review_with_candidate(batch: Sample) -> Review:
    review = Review(id=uuid4(), created_at=NOW)
    review.start(baseline_version=1, samples=[batch])
    review.record_judgment(batch.id, judgment(Verdict.INCORRECT))
    review.finish_judging()
    review.attach_candidate(2)
    return review


def test_record_evaluation_stores_items_and_scores() -> None:
    review = review_with_candidate(sample())
    earlier = judged(sample())
    review.record_evaluation([earlier], baseline_score=0.5, candidate_score=0.75)
    assert (review.evaluation_items, review.baseline_score, review.candidate_score) == (
        [earlier], 0.5, 0.75,
    )


def test_evaluation_cannot_use_this_reviews_own_samples() -> None:
    batch = sample()
    review = review_with_candidate(batch)
    with pytest.raises(DomainError, match="earlier samples"):
        review.record_evaluation([judged(batch)], baseline_score=0.5, candidate_score=0.75)


def test_evaluation_needs_judged_items() -> None:
    review = review_with_candidate(sample())
    with pytest.raises(DomainError, match="judged"):
        review.record_evaluation([ReviewItem(sample())], baseline_score=0.5, candidate_score=0.5)


def test_stages_advance_through_the_workflow() -> None:
    batch = sample()
    review = Review(id=uuid4(), created_at=NOW)
    assert review.stage is ReviewStage.START
    review.start(baseline_version=1, samples=[batch])
    assert review.stage is ReviewStage.JUDGE
    review.record_judgment(batch.id, judgment(Verdict.INCORRECT))
    review.finish_judging()
    assert review.stage is ReviewStage.PROPOSE
    review.attach_candidate(2)
    assert review.stage is ReviewStage.EVALUATE
    review.record_evaluation([judged(sample())], baseline_score=0.5, candidate_score=0.6)
    assert review.stage is ReviewStage.DECIDE
    review.complete(promoted=True, reason="better", now=NOW)
    assert review.stage is ReviewStage.DONE


@pytest.mark.parametrize("finish", ["complete", "fail"])
def test_finishing_from_any_stage_ends_the_workflow(finish: str) -> None:
    review = running_review()  # in the judge stage
    if finish == "complete":
        review.complete(promoted=False, reason="no errors found", now=NOW)
    else:
        review.fail("judge refused", now=NOW)
    assert review.stage is ReviewStage.DONE


def test_judging_is_only_allowed_in_the_judge_stage() -> None:
    batch = sample()
    review = review_with_candidate(batch)  # now in the evaluate stage
    with pytest.raises(InvalidStateTransition, match="stage evaluate"):
        review.record_judgment(batch.id, judgment())
