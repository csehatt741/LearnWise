import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from datetime import UTC, datetime
from uuid import UUID, uuid4

from pydantic import BaseModel

from learnwise.application.clients.job_scheduler import JobScheduler
from learnwise.application import observability
from learnwise.application.clients.llm import (
    LLMClient,
    LlmError,
    LlmInvalidOutputError,
    LlmPurpose,
    LlmTransientError,
)
from learnwise.application.observability import log_event
from learnwise.application.retry import RetryPolicy, retry
from learnwise.application.schemas import (
    ClassificationOutput,
    JudgmentOutput,
    PromptProposalOutput,
)
from learnwise.application.services.review_prompts import (
    JUDGE_SYSTEM_PROMPT,
    PROPOSER_SYSTEM_PROMPT,
    judge_user_prompt,
    proposer_user_prompt,
)
from learnwise.domain import (
    Classification,
    PromptEvaluationService,
    PromptRepository,
    PromptStatus,
    PromptVersion,
    Review,
    ReviewRepository,
    ReviewStage,
    ReviewStatus,
    Sample,
    SampleRepository,
)

logger = logging.getLogger(__name__)

NO_SAMPLES = "no samples to review"
NO_ERRORS = "no errors found"
NOT_ENOUGH_LABELS = "not enough earlier judged samples to evaluate a candidate"


class ReviewOutcome(StrEnum):
    """How a finished review ended, for metrics and dashboards."""

    PROMOTED = "promoted"
    NOT_PROMOTED = "not_promoted"
    NO_ERRORS = "no_errors"
    NO_SAMPLES = "no_samples"
    NOT_ENOUGH_LABELS = "not_enough_labels"
    FAILED = "failed"


def review_outcome(review: Review) -> ReviewOutcome | None:
    """The outcome of a finished review, None while it is still unfinished."""
    if review.status is ReviewStatus.FAILED:
        return ReviewOutcome.FAILED
    if review.status is not ReviewStatus.COMPLETED:
        return None
    if review.promoted:
        return ReviewOutcome.PROMOTED
    reason = review.reason or ""
    if reason == NO_SAMPLES:
        return ReviewOutcome.NO_SAMPLES
    if reason == NO_ERRORS:
        return ReviewOutcome.NO_ERRORS
    if reason.startswith(NOT_ENOUGH_LABELS):
        return ReviewOutcome.NOT_ENOUGH_LABELS
    return ReviewOutcome.NOT_PROMOTED


@dataclass(frozen=True, slots=True)
class ReviewSettings:
    batch_size: int = 20
    """How many recent, not yet reviewed samples a review judges."""
    eval_size: int = 50
    """How many earlier judged samples the prompts are compared on."""
    min_eval_samples: int = 5
    """Below this many earlier judged samples, no candidate is proposed."""
    max_attempts: int = 3
    """How many times a review may be (re)started before it is failed."""
    retry_policy: RetryPolicy = field(
        default_factory=lambda: RetryPolicy(max_attempts=3, total_timeout=60.0)
    )


class ReviewService:
    """Runs reviews as a staged workflow (start -> judge -> propose -> evaluate ->
    decide), each stage a separate background job.

    `request_review` saves a queued review and schedules its first stage. Each
    `run_stage` job saves its result together with the next stage, then schedules
    that stage. Because the next stage is saved before it is scheduled, a job lost
    in a crash is rescheduled by `recover`, and every stage is safe to repeat.
    A review that fails is compensated: its undecided candidate is rejected.
    """

    def __init__(
        self,
        evaluation_service: PromptEvaluationService,
        prompts_repository: PromptRepository,
        samples_repository: SampleRepository,
        reviews_repository: ReviewRepository,
        judge_client: LLMClient,
        classifier_client: LLMClient,
        scheduler: JobScheduler,
        settings: ReviewSettings = ReviewSettings(),
    ) -> None:
        self._evaluation = evaluation_service
        self._prompts = prompts_repository
        self._samples = samples_repository
        self._reviews = reviews_repository
        self._judge_client = judge_client
        self._classifier_client = classifier_client
        self._scheduler = scheduler
        self._settings = settings
        self._request_lock = asyncio.Lock()
        self._stages: dict[ReviewStage, Callable[[Review], Awaitable[None]]] = {
            ReviewStage.START: self._start,
            ReviewStage.JUDGE: self._judge,
            ReviewStage.PROPOSE: self._propose,
            ReviewStage.EVALUATE: self._evaluate,
            ReviewStage.DECIDE: self._decide,
        }

    async def request_review(self) -> Review:
        """Queue a review and return at once. If a review is already queued or
        running, that one is returned instead of starting another."""
        async with self._request_lock:
            unfinished = await self._reviews.list_unfinished()
            if unfinished:
                review = unfinished[0]
                created = False
            else:
                review = Review(id=uuid4(), created_at=datetime.now(UTC))
                await self._reviews.add(review)
                self._scheduler.schedule_review(review)
                created = True
        # Logged with the request's id: this line links a request to its review.
        log_event(logger, "review.requested", review_id=str(review.id), created=created)
        return review

    async def recover(self) -> None:
        """Reschedule every unfinished review from its saved stage; call at startup.

        A review that was running was interrupted (e.g. by a crash), which counts
        as an attempt; one interrupted too often is failed instead of retried.
        """
        for review in await self._reviews.list_unfinished():
            with observability.bind(review_id=review.id, stage=review.stage.value):
                if review.status is ReviewStatus.RUNNING:
                    review.resume()
                    log_event(
                        logger, "review.recovered", logging.WARNING, attempts=review.attempts
                    )
                    if review.attempts > self._settings.max_attempts:
                        await self._fail(
                            review, f"gave up after {self._settings.max_attempts} attempts"
                        )
                        continue
                    await self._reviews.save(review)
                self._scheduler.schedule_review(review)

    async def run_stage(self, review_id: UUID, stage: ReviewStage) -> None:
        """Run one stage of a review; called by the scheduler's job.

        The stage saves its result and advances `review.stage` in one write, then
        schedules the next stage. A job whose stage no longer matches the saved
        one is a duplicate or stale and does nothing.
        """
        with observability.bind(review_id=review_id, stage=stage.value):
            review = await self._reviews.get(review_id)
            if review is None or review.is_finished or review.stage is not stage:
                log_event(logger, "review.stage.skipped", reason="stale or duplicate job")
                return
            started = time.perf_counter()
            log_event(logger, "review.stage.started", attempts=review.attempts)
            try:
                await self._stages[stage](review)
            except (LlmError, TimeoutError) as exc:
                await self._fail(review, f"{type(exc).__name__}: {exc}")
            log_event(
                logger,
                "review.stage.finished",
                next_stage=review.stage.value,
                status=review.status.value,
                duration_ms=round((time.perf_counter() - started) * 1000, 1),
            )
            if not review.is_finished:
                self._scheduler.schedule_review(review)

    # --- stages -----------------------------------------------------------

    async def _start(self, review: Review) -> None:
        baseline = await self._prompts.get_active()
        if baseline is None:
            return await self._fail(review, "no active prompt version")
        samples = await self._samples.list_unreviewed(self._settings.batch_size)
        review.start(baseline.version, samples)
        log_event(
            logger,
            "review.started",
            baseline_version=baseline.version,
            samples=len(samples),
            sample_ids=[str(s.id) for s in samples],
        )
        if not samples:
            return await self._complete(review, False, NO_SAMPLES)
        await self._reviews.save(review)

    async def _judge(self, review: Review) -> None:
        for item in review.pending_items():
            output = await self._generate(
                self._judge_client,
                JUDGE_SYSTEM_PROMPT,
                judge_user_prompt(item.sample),
                JudgmentOutput,
                LlmPurpose.JUDGE,
            )
            review.record_judgment(item.sample.id, output.to_domain())
            await self._reviews.save(review)  # checkpoint after every sample
            log_event(
                logger,
                "review.judged",
                sample_id=str(item.sample.id),
                classified_as=item.sample.output.category.value,
                verdict=output.verdict.value,
                expected=output.expected_category.value,
            )

        if not review.errors():
            return await self._complete(review, False, NO_ERRORS)
        if not await self._enough_earlier_items(review):
            return await self._complete(
                review,
                False,
                f"{NOT_ENOUGH_LABELS} (need {self._settings.min_eval_samples})",
            )
        review.finish_judging()
        await self._reviews.save(review)

    async def _propose(self, review: Review) -> None:
        # A candidate stored just before a crash is reused, not proposed again.
        candidate = await self._prompts.get_by_review(review.id)
        if candidate is None:
            baseline = await self._prompt(review.baseline_version)
            proposal = await self._generate(
                self._judge_client,
                PROPOSER_SYSTEM_PROMPT,
                proposer_user_prompt(baseline.instructions, review.errors()),
                PromptProposalOutput,
                LlmPurpose.PROPOSE,
            )
            candidate = PromptVersion(
                id=uuid4(),
                version=await self._prompts.next_version(),
                instructions=proposal.instructions,
                parent_version=baseline,
                reason=proposal.reason,
                review=review,
                status=PromptStatus.CANDIDATE,
                created_at=datetime.now(UTC),
            )
            await self._prompts.add(candidate)
        review.attach_candidate(candidate.version)
        await self._reviews.save(review)
        log_event(
            logger,
            "review.candidate_proposed",
            candidate_version=candidate.version,
            parent_version=review.baseline_version,
            errors=len(review.errors()),
            instructions_chars=len(candidate.instructions),
            reason=candidate.reason,
        )

    async def _evaluate(self, review: Review) -> None:
        items = await self._reviews.list_earlier_items(review.id, self._settings.eval_size)
        samples = [item.sample for item in items]
        expected = {item.sample.id: item.judgment.expected for item in items if item.judgment}
        baseline = await self._prompt(review.baseline_version)
        candidate = await self._prompt(review.candidate_version)

        baseline_predictions = await self._predict(baseline.instructions, samples)
        candidate_predictions = await self._predict(candidate.instructions, samples)
        review.record_evaluation(
            items,
            self._evaluation.accuracy(baseline_predictions, expected),
            self._evaluation.accuracy(candidate_predictions, expected),
        )
        await self._reviews.save(review)
        log_event(
            logger,
            "review.evaluated",
            samples=len(items),
            baseline_score=review.baseline_score,
            candidate_score=review.candidate_score,
        )

    async def _decide(self, review: Review) -> None:
        assert review.baseline_score is not None and review.candidate_score is not None
        candidate = await self._prompt(review.candidate_version)
        not_worse = self._evaluation.should_promote(review.baseline_score, review.candidate_score)
        scores = (
            f"candidate {review.candidate_score:.0%} vs baseline {review.baseline_score:.0%} "
            f"on {len(review.evaluation_items)} earlier samples"
        )

        if candidate.status is PromptStatus.CANDIDATE:  # not decided yet
            if not_worse and await self._prompts.promote(
                candidate.version, expected_active_version=review.baseline_version
            ):
                candidate = await self._prompt(candidate.version)
            else:
                await self._prompts.reject(candidate.version)
                candidate = await self._prompt(candidate.version)

        if candidate.status in (PromptStatus.ACTIVE, PromptStatus.RETIRED):
            await self._complete(review, True, f"promoted: {scores}")
        elif not_worse:
            await self._complete(
                review, False, f"not promoted: active prompt changed during the review ({scores})"
            )
        else:
            await self._complete(review, False, f"not promoted: performed worse ({scores})")

    # --- stage helpers ----------------------------------------------------

    async def _enough_earlier_items(self, review: Review) -> bool:
        earlier = await self._reviews.list_earlier_items(
            review.id, self._settings.min_eval_samples
        )
        return len(earlier) >= self._settings.min_eval_samples

    async def _predict(
        self, instructions: str, samples: Sequence[Sample]
    ) -> dict[UUID, Classification]:
        predictions: dict[UUID, Classification] = {}
        for sample in samples:
            try:
                output = await self._generate(
                    self._classifier_client,
                    instructions,
                    sample.input,
                    ClassificationOutput,
                    LlmPurpose.EVALUATE,
                )
            except LlmInvalidOutputError:
                continue  # no valid answer counts as a wrong one
            predictions[sample.id] = output.to_domain()
        return predictions

    # --- helpers ----------------------------------------------------------

    async def _complete(self, review: Review, promoted: bool, reason: str) -> None:
        review.complete(promoted, reason, datetime.now(UTC))
        await self._reviews.save(review)
        log_event(
            logger,
            "review.decided",
            outcome=(review_outcome(review) or ReviewOutcome.NOT_PROMOTED).value,
            promoted=promoted,
            candidate_version=review.candidate_version,
            reason=reason,
        )

    async def _fail(self, review: Review, error: str) -> None:
        """Fail the review and undo what it left behind (the saga's compensation):
        a proposed candidate that was never decided is rejected."""
        if review.candidate_version is not None:
            candidate = await self._prompts.get_by_version(review.candidate_version)
            if candidate is not None and candidate.status is PromptStatus.CANDIDATE:
                await self._prompts.reject(candidate.version)
        review.fail(error, datetime.now(UTC))
        await self._reviews.save(review)
        log_event(
            logger,
            "review.failed",
            logging.ERROR,
            error=error,
            attempts=review.attempts,
            rejected_candidate=review.candidate_version,
        )

    async def _prompt(self, version: int | None) -> PromptVersion:
        prompt = await self._prompts.get_by_version(version) if version is not None else None
        if prompt is None:
            raise LookupError(f"prompt version {version} not found")
        return prompt

    async def _generate[M: BaseModel](
        self,
        client: LLMClient,
        system_prompt: str,
        user_prompt: str,
        output_type: type[M],
        purpose: LlmPurpose,
    ) -> M:
        return await retry(
            lambda: client.generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                output_type=output_type,
                purpose=purpose,
            ),
            self._settings.retry_policy,
            is_retryable=lambda exc: isinstance(exc, LlmTransientError | LlmInvalidOutputError),
        )

