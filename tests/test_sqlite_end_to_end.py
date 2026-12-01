"""Both services over the real SQLite repositories, including a crash and restart."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from learnwise.application.clients import LLMClient
from learnwise.application.retry import RetryPolicy
from learnwise.application.services import ProcessMessageService, ReviewService, ReviewSettings
from learnwise.domain import PromptEvaluationService, PromptStatus, PromptVersion, ReviewStatus
from learnwise.infrastructure.sqlite import (
    Database,
    SqlitePromptRepository,
    SqliteReviewRepository,
    SqliteSampleRepository,
)
from tests.application.fakes import Crash, RecordingScheduler
from tests.application.test_review_service import (
    BASELINE,
    EARLIER,
    IMPROVED,
    NEW,
    ReviewProvider,
)

NO_WAIT = RetryPolicy(max_attempts=2, base_delay=0, max_delay=0, total_timeout=5)


class App:
    """The services wired to one database file, like the host does. Each start is a
    new process: a fresh scheduler (queued jobs are lost) and startup recovery."""

    def __init__(self, path: Path, provider: ReviewProvider) -> None:
        self.path = path
        self.provider = provider

    async def start(self) -> "App":
        self.db = Database(self.path)
        await self.db.connect()
        try:
            return await self._wire()
        except BaseException:
            await self.db.close()  # an open connection's thread would keep pytest alive
            raise

    async def _wire(self) -> "App":
        self.prompts = SqlitePromptRepository(self.db)
        self.reviews = SqliteReviewRepository(self.db)
        samples = SqliteSampleRepository(self.db)
        llm = LLMClient(self.provider)
        self.scheduler = RecordingScheduler()
        self.process = ProcessMessageService(
            prompts_repository=self.prompts,
            samples_repository=samples,
            llm_client=llm,
            retry_policy=NO_WAIT,
        )
        self.review = ReviewService(
            evaluation_service=PromptEvaluationService(),
            prompts_repository=self.prompts,
            samples_repository=samples,
            reviews_repository=self.reviews,
            judge_client=llm,
            classifier_client=llm,
            scheduler=self.scheduler,
            settings=ReviewSettings(retry_policy=NO_WAIT),
        )
        await self.review.recover()
        return self

    async def run_jobs(self) -> None:
        await self.scheduler.drain(self.review.run_stage)

    async def restart(self) -> "App":
        await self.db.close()
        return await self.start()


@pytest.fixture
async def app(tmp_path: Path) -> AsyncIterator[App]:
    a = await App(tmp_path / "learnwise.db", ReviewProvider(IMPROVED)).start()
    await a.prompts.add(
        PromptVersion(
            id=uuid4(),
            version=1,
            instructions=BASELINE,
            parent_version=None,
            reason="seed",
            review=None,
            status=PromptStatus.ACTIVE,
            created_at=datetime.now(UTC),
        )
    )
    yield a
    await a.db.close()


async def test_improvement_loop_survives_a_crash_mid_review(app: App) -> None:
    # Round 1: the first review only labels samples (nothing earlier to evaluate on).
    for message in EARLIER:
        await app.process.process_message(message)
    first = await app.review.request_review()
    await app.run_jobs()
    assert "not enough earlier" in (await app.reviews.get(first.id)).reason

    # Round 2: crash on the second judge call of the next review.
    for i, message in enumerate(NEW):
        await app.process.process_message(message, idempotency_key=f"req-{i}")
    calls_before = app.provider.judge_calls

    def crash_on_second(call: int) -> None:
        if call == calls_before + 2:
            raise Crash()

    app.provider.on_judge = crash_on_second
    second = await app.review.request_review()
    with pytest.raises(Crash):
        await app.run_jobs()

    # The process dies; a new one starts from the database file.
    await app.restart()
    interrupted = await app.reviews.get(second.id)
    assert interrupted.status is ReviewStatus.RUNNING
    assert len(interrupted.judged_items()) == 1

    await app.run_jobs()
    done = await app.reviews.get(second.id)
    assert done.status is ReviewStatus.COMPLETED
    assert done.promoted is True
    assert done.attempts == 2
    assert app.provider.judge_calls == calls_before + len(NEW) + 1  # no sample judged twice

    active = await app.prompts.get_active()
    assert active.version == 2
    assert active.instructions == IMPROVED
    assert active.parent_version.version == 1
    assert active.review.id == second.id
    assert (await app.prompts.get_by_version(1)).status is PromptStatus.RETIRED

    # A retried request with the same key returns the stored sample.
    replay = await app.process.process_message(NEW[0], idempotency_key="req-0")
    assert replay.prompt_version.version == 1  # produced before the promotion
