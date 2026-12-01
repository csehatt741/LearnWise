from datetime import UTC, datetime
from uuid import UUID, uuid4

from learnwise.infrastructure.scheduling import InProcessJobScheduler
from learnwise.domain import Review, ReviewStage


def review(stage: ReviewStage) -> Review:
    r = Review(id=uuid4(), created_at=datetime.now(UTC))
    r.stage = stage
    return r


async def test_runs_jobs_in_order_including_ones_scheduled_by_jobs() -> None:
    scheduler = InProcessJobScheduler()
    ran: list[ReviewStage] = []
    first = review(ReviewStage.START)

    async def run_stage(review_id: UUID, stage: ReviewStage) -> None:
        ran.append(stage)
        if stage is ReviewStage.START:  # a stage schedules the next one
            first.stage = ReviewStage.JUDGE
            scheduler.schedule_review(first)

    scheduler.schedule_review(first)
    scheduler.schedule_review(review(ReviewStage.DECIDE))
    scheduler.start(run_stage)
    await scheduler.join()
    await scheduler.stop()
    assert ran == [ReviewStage.START, ReviewStage.DECIDE, ReviewStage.JUDGE]


async def test_a_failing_job_does_not_stop_the_worker() -> None:
    scheduler = InProcessJobScheduler()
    ran: list[ReviewStage] = []

    async def run_stage(review_id: UUID, stage: ReviewStage) -> None:
        ran.append(stage)
        if stage is ReviewStage.JUDGE:
            raise RuntimeError("bug in a stage")

    scheduler.start(run_stage)
    scheduler.schedule_review(review(ReviewStage.JUDGE))
    scheduler.schedule_review(review(ReviewStage.EVALUATE))
    await scheduler.join()
    await scheduler.stop()
    assert ran == [ReviewStage.JUDGE, ReviewStage.EVALUATE]


async def test_stop_is_safe_when_idle_or_not_started() -> None:
    scheduler = InProcessJobScheduler()
    await scheduler.stop()  # never started

    async def run_stage(review_id: UUID, stage: ReviewStage) -> None: ...

    scheduler.start(run_stage)
    await scheduler.stop()  # waiting for jobs
    await scheduler.stop()  # already stopped
