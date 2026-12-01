import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from uuid import UUID

from learnwise.application.observability import bind, event_extra
from learnwise.domain import Review, ReviewStage

logger = logging.getLogger(__name__)

RunStage = Callable[[UUID, ReviewStage], Awaitable[None]]


class InProcessJobScheduler:
    """`JobScheduler` backed by an in-memory queue and one background task.

    Jobs run one at a time, in the order they were scheduled. The queue is not
    durable, and does not need to be: every scheduled stage is already saved on
    its review, so jobs lost when the process stops are rescheduled at startup by
    `ReviewService.recover`.
    """

    def __init__(self) -> None:
        self._queue: asyncio.Queue[tuple[UUID, ReviewStage]] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None

    def schedule_review(self, review: Review) -> None:
        self._queue.put_nowait((review.id, review.stage))

    def start(self, run_stage: RunStage) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._work(run_stage), name="review-jobs")

    async def stop(self) -> None:
        """Stop after the current job is cancelled; queued jobs are dropped."""
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def join(self) -> None:
        """Wait until every scheduled job, including ones they schedule, has run."""
        await self._queue.join()

    async def _work(self, run_stage: RunStage) -> None:
        while True:
            review_id, stage = await self._queue.get()
            try:
                await run_stage(review_id, stage)
            except Exception:
                # The review keeps its saved stage and is picked up again by
                # `recover` on the next start.
                with bind(review_id=review_id, stage=stage.value):
                    logger.exception("review stage job failed", extra=event_extra("job.failed"))
            finally:
                self._queue.task_done()
