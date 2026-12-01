from typing import Protocol

from learnwise.domain.model.reviews import Review


class JobScheduler(Protocol):
    """Runs review stages in the background, implemented outside the application.

    The review is already saved with its next stage when it is scheduled, so the
    database, not the scheduler, is the source of truth: a job lost in a crash is
    recovered from the stored stage, and a duplicate or stale job is ignored.
    """

    def schedule_review(self, review: Review) -> None:
        """Queue a job that runs `review.stage` for this review.

        Must return immediately without running the stage; the job later calls
        `ReviewService.run_stage(review.id, review.stage)`.
        """
        ...
