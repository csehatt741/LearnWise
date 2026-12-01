import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import UUID, uuid4

from pydantic import BaseModel

from learnwise.application.clients.llm import (
    LLMClient,
    LlmError,
    LlmInvalidOutputError,
    LlmTransientError,
)
from learnwise.application.errors import ReviewNotFound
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
    ReviewStatus,
    Sample,
    SampleRepository,
)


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
    """Starts reviews and works through them in the background.

    `request_review` only queues; `run_pending` (called by the worker) does the
    work. Every step saves its result before the next one starts and is safe to
    repeat, so a review interrupted by a crash resumes where it stopped.
    """

    def __init__(
        self,
        evaluation_service: PromptEvaluationService,
        prompts_repository: PromptRepository,
        samples_repository: SampleRepository,
        reviews_repository: ReviewRepository,
        judge_client: LLMClient,
        classifier_client: LLMClient,
        settings: ReviewSettings = ReviewSettings(),
    ) -> None:
        self._evaluation = evaluation_service
        self._prompts = prompts_repository
        self._samples = samples_repository
        self._reviews = reviews_repository
        self._judge_client = judge_client
        self._classifier_client = classifier_client
        self._settings = settings
        self._request_lock = asyncio.Lock()

    async def request_review(self) -> Review:
        """Queue a review and return at once. If a review is already queued or
        running, that one is returned instead of starting another."""
        async with self._request_lock:
            unfinished = await self._reviews.list_unfinished()
            if unfinished:
                review = unfinished[0]
            else:
                review = Review(id=uuid4(), created_at=datetime.now(UTC))
                await self._reviews.add(review)
        return review

    async def get_review(self, review_id: UUID) -> Review:
        review = await self._reviews.get(review_id)
        if review is None:
            raise ReviewNotFound(review_id)
        return review

    async def run_pending(self) -> None:
        """Work through every queued or interrupted review, oldest first."""
        for review in await self._reviews.list_unfinished():
            await self._run(review)

    # --- one review -------------------------------------------------------

    async def _run(self, review: Review) -> None:
        if review.status is ReviewStatus.QUEUED:
            await self._start(review)
        else:
            review.resume()
            if review.attempts > self._settings.max_attempts:
                review.fail(f"gave up after {self._settings.max_attempts} attempts", datetime.now(UTC))
            await self._reviews.save(review)
        if review.is_finished:
            return

        try:
            await self._judge(review)
            if not review.errors():
                return await self._complete(review, False, "no errors found")
            if review.candidate_version is None:
                if not await self._enough_earlier_items(review):
                    return await self._complete(
                        review,
                        False,
                        "not enough earlier judged samples to evaluate a candidate "
                        f"(need {self._settings.min_eval_samples})",
                    )
                await self._propose(review)
            if review.baseline_score is None:
                await self._evaluate(review)
            await self._decide(review)
        except (LlmError, TimeoutError) as exc:
            review.fail(f"{type(exc).__name__}: {exc}", datetime.now(UTC))
            await self._reviews.save(review)

    async def _start(self, review: Review) -> None:
        baseline = await self._prompts.get_active()
        if baseline is None:
            review.fail("no active prompt version", datetime.now(UTC))
            await self._reviews.save(review)
            return
        samples = await self._samples.list_unreviewed(self._settings.batch_size)
        review.start(baseline.version, samples)
        await self._reviews.save(review)
        if not samples:
            await self._complete(review, False, "no samples to review")

    async def _judge(self, review: Review) -> None:
        for item in review.pending_items():
            output = await self._generate(
                self._judge_client,
                JUDGE_SYSTEM_PROMPT,
                judge_user_prompt(item.sample),
                JudgmentOutput,
            )
            review.record_judgment(item.sample.id, output.to_domain())
            await self._reviews.save(review)  # checkpoint after every sample

    async def _enough_earlier_items(self, review: Review) -> bool:
        earlier = await self._reviews.list_earlier_items(
            review.id, self._settings.min_eval_samples
        )
        return len(earlier) >= self._settings.min_eval_samples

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
            )
            candidate = PromptVersion(
                id=uuid4(),
                version=await self._prompts.next_version(),
                instructions=proposal.instructions,
                parent_version=baseline.version,
                reason=proposal.reason,
                review_id=review.id,
                status=PromptStatus.CANDIDATE,
                created_at=datetime.now(UTC),
            )
            await self._prompts.add(candidate)
        review.attach_candidate(candidate.version)
        await self._reviews.save(review)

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

    async def _predict(
        self, instructions: str, samples: Sequence[Sample]
    ) -> dict[UUID, Classification]:
        predictions: dict[UUID, Classification] = {}
        for sample in samples:
            try:
                output = await self._generate(
                    self._classifier_client, instructions, sample.input, ClassificationOutput
                )
            except LlmInvalidOutputError:
                continue  # no valid answer counts as a wrong one
            predictions[sample.id] = output.to_domain()
        return predictions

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

    # --- helpers ----------------------------------------------------------

    async def _complete(self, review: Review, promoted: bool, reason: str) -> None:
        review.complete(promoted, reason, datetime.now(UTC))
        await self._reviews.save(review)

    async def _prompt(self, version: int | None) -> PromptVersion:
        prompt = await self._prompts.get_by_version(version) if version is not None else None
        if prompt is None:
            raise LookupError(f"prompt version {version} not found")
        return prompt

    async def _generate[M: BaseModel](
        self, client: LLMClient, system_prompt: str, user_prompt: str, output_type: type[M]
    ) -> M:
        return await retry(
            lambda: client.generate(
                system_prompt=system_prompt, user_prompt=user_prompt, output_type=output_type
            ),
            self._settings.retry_policy,
            is_retryable=lambda exc: isinstance(exc, LlmTransientError | LlmInvalidOutputError),
        )

