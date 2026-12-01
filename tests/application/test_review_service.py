import json
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import pytest

from learnwise.application.clients import LLMClient, LlmPermanentError, LlmReply
from learnwise.application.retry import RetryPolicy
from learnwise.application.services import ReviewService, ReviewSettings
from learnwise.application.services.review_prompts import (
    JUDGE_SYSTEM_PROMPT,
    PROPOSER_SYSTEM_PROMPT,
)
from learnwise.domain import (
    Category,
    Classification,
    Judgment,
    PromptEvaluationService,
    PromptStatus,
    PromptVersion,
    Review,
    ReviewStage,
    ReviewStatus,
    Sample,
    Verdict,
)
from tests.application.fakes import (
    Crash,
    InMemoryPromptRepository,
    InMemoryReviewRepository,
    InMemorySampleRepository,
    RecordingScheduler,
)

T0 = datetime(2026, 11, 1, tzinfo=UTC)

# The test "truth": the message prefix names the correct category.
TRUTH = {
    "match": Category.MATCH_RESULT,
    "player": Category.PLAYER_INFORMATION,
    "team": Category.TEAM_INFORMATION,
    "other": Category.OTHER,
}

BASELINE = "BASELINE prompt: classify football questions into a category."
IMPROVED = "IMPROVED prompt: questions about clubs and stadiums are team_information."
WORSE = "WORSE prompt: answer other for every single question you get."

EARLIER = [  # judged by an earlier review; baseline gets the team ones wrong (4/6)
    "team: who manages Arsenal?",
    "team: where does Inter play?",
    "match: who won the 2022 World Cup final?",
    "player: how old is Messi?",
    "other: what is the capital of France?",
    "match: what was the score in El Clasico?",
]
NEW = [  # not reviewed yet; baseline gets the team one wrong
    "team: what is Bayern's stadium called?",
    "match: who won the Champions League final in 2024?",
    "player: where did Haaland play before City?",
]


def truth(message: str) -> Category:
    return TRUTH[message.split(":", 1)[0]]


def classify(instructions: str, message: str) -> Category:
    """How the fake classifier behaves under each prompt."""
    if "IMPROVED" in instructions:
        return truth(message)
    if "WORSE" in instructions:
        return Category.OTHER
    category = truth(message)
    return Category.OTHER if category is Category.TEAM_INFORMATION else category


class ReviewProvider:
    """Fake LLMProvider answering as judge, proposer or classifier depending on
    the system prompt. Hooks let a test crash or alter replies at chosen calls."""

    def __init__(self, proposal: str = IMPROVED) -> None:
        self.proposal = proposal
        self.judge_calls = 0
        self.propose_calls = 0
        self.classify_calls: list[tuple[str, str]] = []
        self.on_judge: Callable[[int], None] | None = None
        self.on_classify: Callable[[str, str], str | None] | None = None

    model = "review-fake"

    async def generate_structured(
        self, *, system_prompt: str, user_prompt: str, json_schema: dict[str, Any]
    ) -> LlmReply:
        return LlmReply(content=self._answer(system_prompt, user_prompt), model=self.model)

    def _answer(self, system_prompt: str, user_prompt: str) -> str:
        if system_prompt == JUDGE_SYSTEM_PROMPT:
            self.judge_calls += 1
            if self.on_judge:
                self.on_judge(self.judge_calls)
            sample = json.loads(user_prompt)
            expected = truth(sample["message"])
            verdict = "correct" if sample["classification"] == expected.value else "incorrect"
            return json.dumps(
                {"verdict": verdict, "expected_category": expected.value, "rationale": "prefix"}
            )
        if system_prompt == PROPOSER_SYSTEM_PROMPT:
            self.propose_calls += 1
            return json.dumps({"instructions": self.proposal, "reason": "fix team questions"})
        self.classify_calls.append((system_prompt, user_prompt))
        if self.on_classify and (override := self.on_classify(system_prompt, user_prompt)):
            return override
        return json.dumps({"category": classify(system_prompt, user_prompt).value})


def make_sample(message: str, created_at: datetime) -> Sample:
    return Sample(
        id=uuid4(),
        input=message,
        output=Classification(classify(BASELINE, message)),
        prompt_version=BASELINE_PROMPT,
        created_at=created_at,
    )


def make_prompt(version: int, instructions: str, status: PromptStatus) -> PromptVersion:
    return PromptVersion(
        id=uuid4(),
        version=version,
        instructions=instructions,
        parent_version=None,
        reason="seed",
        review=None,
        status=status,
        created_at=T0,
    )


BASELINE_PROMPT = make_prompt(1, BASELINE, PromptStatus.ACTIVE)


class World:
    def __init__(
        self,
        earlier: list[str] = EARLIER,
        new: list[str] = NEW,
        proposal: str = IMPROVED,
        active_prompt: bool = True,
    ) -> None:
        self.reviews = InMemoryReviewRepository()
        self.samples = InMemorySampleRepository(self.reviews)
        self.prompts = InMemoryPromptRepository(
            BASELINE_PROMPT if active_prompt else None
        )
        self.provider = ReviewProvider(proposal)
        self.earlier = [make_sample(m, T0 + timedelta(minutes=i)) for i, m in enumerate(earlier)]
        self.new = [make_sample(m, T0 + timedelta(days=1, minutes=i)) for i, m in enumerate(new)]
        self.samples.samples.extend(self.earlier + self.new)
        self.scheduler = RecordingScheduler()

    async def seed_earlier_review(self) -> None:
        """A finished review whose judged items are the ground truth for evaluation."""
        review = Review(id=uuid4(), created_at=T0)
        review.start(1, self.earlier)
        for s in self.earlier:
            verdict = Verdict.CORRECT if s.output.category is truth(s.input) else Verdict.INCORRECT
            review.record_judgment(s.id, Judgment(verdict, Classification(truth(s.input)), "seed"))
        review.complete(False, "seed", T0)
        await self.reviews.add(review)

    def service(self) -> ReviewService:
        """A service over this world's storage and the current process's scheduler."""
        llm = LLMClient(self.provider)
        settings = ReviewSettings(
            batch_size=20,
            eval_size=50,
            min_eval_samples=5,
            max_attempts=3,
            retry_policy=RetryPolicy(max_attempts=2, base_delay=0, max_delay=0, total_timeout=5),
        )
        return ReviewService(
            evaluation_service=PromptEvaluationService(),
            prompts_repository=self.prompts,
            samples_repository=self.samples,
            reviews_repository=self.reviews,
            judge_client=llm,
            classifier_client=llm,
            scheduler=self.scheduler,
            settings=settings,
        )

    async def run(self, service: ReviewService) -> None:
        """Run scheduled stage jobs until none are left, like the background worker."""
        await self.scheduler.drain(service.run_stage)

    async def restart(self) -> ReviewService:
        """A new process over the same storage: queued jobs are lost, and startup
        recovery reschedules unfinished reviews from their saved stage."""
        self.scheduler = RecordingScheduler()
        service = self.service()
        await service.recover()
        return service

    async def request_and_run(self) -> Review:
        service = self.service()
        review = await service.request_review()
        await self.run(service)
        stored = await self.reviews.get(review.id)
        assert stored is not None
        return stored


@pytest.fixture
async def world() -> World:
    w = World()
    await w.seed_earlier_review()
    return w


# --- requesting -------------------------------------------------------------


async def test_request_queues_review_and_returns_at_once(world: World) -> None:
    review = await world.service().request_review()
    assert review.status is ReviewStatus.QUEUED
    assert world.provider.judge_calls == 0  # nothing ran yet


async def test_second_request_returns_the_unfinished_review(world: World) -> None:
    service = world.service()
    first = await service.request_review()
    second = await service.request_review()
    assert second.id == first.id
    assert len(await world.reviews.list_unfinished()) == 1


# --- outcomes ---------------------------------------------------------------


async def test_better_candidate_is_promoted(world: World) -> None:
    review = await world.request_and_run()

    assert review.status is ReviewStatus.COMPLETED
    assert review.promoted is True
    assert review.reason.startswith("promoted")
    assert review.attempts == 1
    # which samples were reviewed, and what the judge said
    assert {i.sample.id for i in review.items} == {s.id for s in world.new}
    assert [i.judgment.verdict for i in review.errors()] == [Verdict.INCORRECT]
    # evaluated on earlier samples only
    assert {i.sample.id for i in review.evaluation_items} == {s.id for s in world.earlier}
    assert all(
        i.judgment.expected.category is truth(i.sample.input) for i in review.evaluation_items
    )
    assert review.baseline_score == pytest.approx(4 / 6)
    assert review.candidate_score == 1.0
    # what changed
    candidate = world.prompts.prompts[2]
    assert candidate.status is PromptStatus.ACTIVE
    assert candidate.instructions == IMPROVED
    assert candidate.parent_version is not None
    assert candidate.parent_version.version == 1
    assert candidate.review is not None
    assert candidate.review.id == review.id
    assert candidate.reason == "fix team questions"
    assert world.prompts.prompts[1].status is PromptStatus.RETIRED


async def test_worse_candidate_is_rejected() -> None:
    world = World(proposal=WORSE)
    await world.seed_earlier_review()
    review = await world.request_and_run()

    assert review.promoted is False
    assert "worse" in review.reason
    assert review.candidate_score < review.baseline_score
    assert world.prompts.prompts[2].status is PromptStatus.REJECTED
    assert world.prompts.prompts[1].status is PromptStatus.ACTIVE


async def test_not_promoted_if_active_prompt_changed_during_review(world: World) -> None:
    def someone_else_promotes(instructions: str, message: str) -> None:
        if world.prompts.prompts[1].status is PromptStatus.ACTIVE:
            world.prompts.prompts[1] = replace(world.prompts.prompts[1], status=PromptStatus.RETIRED)
            world.prompts.prompts[9] = make_prompt(9, "manual", PromptStatus.ACTIVE)

    world.provider.on_classify = someone_else_promotes
    review = await world.request_and_run()

    assert review.promoted is False
    assert "changed" in review.reason
    assert world.prompts.prompts[2].status is PromptStatus.REJECTED
    assert world.prompts.prompts[9].status is PromptStatus.ACTIVE


async def test_no_samples_to_review() -> None:
    world = World(new=[])
    await world.seed_earlier_review()
    review = await world.request_and_run()
    assert review.status is ReviewStatus.COMPLETED
    assert review.reason == "no samples to review"
    assert world.provider.judge_calls == 0


async def test_no_errors_found_means_no_proposal() -> None:
    world = World(new=["match: who won?", "player: who is Pedri?"])
    await world.seed_earlier_review()
    review = await world.request_and_run()
    assert review.reason == "no errors found"
    assert len(review.judged_items()) == 2
    assert world.provider.propose_calls == 0


async def test_first_review_cannot_evaluate_without_earlier_judgments() -> None:
    world = World()  # no earlier review seeded
    review = await world.request_and_run()
    assert review.promoted is False
    assert "not enough earlier judged samples" in review.reason
    assert world.provider.propose_calls == 0
    assert len(review.judged_items()) == len(world.samples.samples)  # labels for the next review


async def test_invalid_output_during_evaluation_counts_as_wrong(world: World) -> None:
    def candidate_breaks_on_arsenal(instructions: str, message: str) -> str | None:
        return "not json" if instructions == IMPROVED and "Arsenal" in message else None

    world.provider.on_classify = candidate_breaks_on_arsenal
    review = await world.request_and_run()
    assert review.candidate_score == pytest.approx(5 / 6)
    assert review.promoted is True


async def test_no_active_prompt_fails_the_review() -> None:
    world = World(active_prompt=False)
    review = await world.request_and_run()
    assert review.status is ReviewStatus.FAILED
    assert review.error == "no active prompt version"


async def test_judge_error_fails_review_but_keeps_judgments(world: World) -> None:
    def refuse_second(call: int) -> None:
        if call >= 2:
            raise LlmPermanentError("400 refused")

    world.provider.on_judge = refuse_second
    review = await world.request_and_run()
    assert review.status is ReviewStatus.FAILED
    assert "LlmPermanentError" in review.error
    assert len(review.judged_items()) == 1


# --- crashes and restarts ---------------------------------------------------


async def test_crash_while_judging_resumes_without_rejudging(world: World) -> None:
    def crash_on_second(call: int) -> None:
        if call == 2:
            raise Crash()

    world.provider.on_judge = crash_on_second
    service = world.service()
    review = await service.request_review()
    with pytest.raises(Crash):
        await world.run(service)

    stored = await world.reviews.get(review.id)
    assert (stored.status, stored.stage) == (ReviewStatus.RUNNING, ReviewStage.JUDGE)
    assert len(stored.judged_items()) == 1  # first judgment was checkpointed

    await world.run(await world.restart())
    done = await world.reviews.get(review.id)
    assert done.status is ReviewStatus.COMPLETED
    assert done.attempts == 2
    assert len(done.judged_items()) == 3
    assert world.provider.judge_calls == 4  # 2 before the crash + 2 remaining, none repeated


async def test_crash_after_candidate_stored_reuses_it(world: World) -> None:
    def crash() -> None:
        raise Crash()

    world.prompts.after["add"] = crash
    service = world.service()
    review = await service.request_review()
    with pytest.raises(Crash):
        await world.run(service)
    stored = await world.reviews.get(review.id)
    assert (stored.stage, stored.candidate_version) == (ReviewStage.PROPOSE, None)  # not saved

    await world.run(await world.restart())
    done = await world.reviews.get(review.id)
    assert done.promoted is True
    assert done.candidate_version == 2
    assert world.provider.propose_calls == 1
    assert sorted(world.prompts.prompts) == [1, 2]  # no duplicate candidate


async def test_crash_after_promotion_completes_as_promoted(world: World) -> None:
    def crash() -> None:
        raise Crash()

    world.prompts.after["promote"] = crash
    service = world.service()
    review = await service.request_review()
    with pytest.raises(Crash):
        await world.run(service)
    assert (await world.reviews.get(review.id)).stage is ReviewStage.DECIDE
    classify_calls = len(world.provider.classify_calls)

    await world.run(await world.restart())
    done = await world.reviews.get(review.id)
    assert done.status is ReviewStatus.COMPLETED
    assert done.promoted is True
    assert len(world.provider.classify_calls) == classify_calls  # evaluation not repeated
    assert world.prompts.prompts[2].status is PromptStatus.ACTIVE


async def test_review_that_keeps_crashing_is_failed(world: World) -> None:
    def always_crash(call: int) -> None:
        raise Crash()

    world.provider.on_judge = always_crash
    service = world.service()
    review = await service.request_review()
    with pytest.raises(Crash):  # attempt 1
        await world.run(service)
    for _ in range(2):  # attempts 2 and 3
        with pytest.raises(Crash):
            await world.run(await world.restart())

    await world.run(await world.restart())  # attempt 4 is over the limit
    done = await world.reviews.get(review.id)
    assert done.status is ReviewStatus.FAILED
    assert done.error == "gave up after 3 attempts"
    assert world.provider.judge_calls == 3


# --- staged workflow --------------------------------------------------------


async def test_each_stage_schedules_the_next(world: World) -> None:
    review = await world.request_and_run()
    assert review.stage is ReviewStage.DONE
    assert [stage for _, stage in world.scheduler.history] == [
        ReviewStage.START,
        ReviewStage.JUDGE,
        ReviewStage.PROPOSE,
        ReviewStage.EVALUATE,
        ReviewStage.DECIDE,
    ]


async def test_duplicate_and_stale_jobs_do_nothing(world: World) -> None:
    service = world.service()
    review = await service.request_review()
    world.scheduler.jobs.append(world.scheduler.jobs[0])  # the same job delivered twice
    await world.run(service)  # the second START job finds the review already judging
    assert world.provider.judge_calls == len(world.new)  # the batch was judged once

    judge_calls = world.provider.judge_calls
    await service.run_stage(review.id, ReviewStage.JUDGE)  # long after the review finished
    assert world.provider.judge_calls == judge_calls
    assert world.scheduler.jobs == []


async def test_recovery_reschedules_a_review_whose_job_was_lost(world: World) -> None:
    review = await world.service().request_review()  # its START job dies with the process

    await world.run(await world.restart())
    done = await world.reviews.get(review.id)
    assert done.status is ReviewStatus.COMPLETED
    assert done.attempts == 1  # it was only queued, so this is its first attempt


async def test_failure_after_proposing_rejects_the_candidate(world: World) -> None:
    def refuse_candidate(instructions: str, message: str) -> str | None:
        if instructions == IMPROVED:
            raise LlmPermanentError("400 refused")
        return None

    world.provider.on_classify = refuse_candidate
    review = await world.request_and_run()
    assert review.status is ReviewStatus.FAILED
    assert review.stage is ReviewStage.DONE
    assert world.prompts.prompts[2].status is PromptStatus.REJECTED  # compensated
    assert world.prompts.prompts[1].status is PromptStatus.ACTIVE
