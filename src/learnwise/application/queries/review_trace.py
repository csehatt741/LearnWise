import difflib
from dataclasses import dataclass
from uuid import UUID

from learnwise.application.clients.llm import LlmCall, LlmCallLog
from learnwise.domain import PromptRepository, PromptVersion, Review, ReviewRepository


@dataclass(frozen=True, slots=True)
class ReviewTrace:
    """Everything that happened in one review: the samples it judged, the prompt
    change it proposed, how both prompts scored, the decision, and every LLM call."""

    review: Review
    baseline: PromptVersion | None
    candidate: PromptVersion | None
    prompt_diff: str | None
    llm_calls: list[LlmCall]


class ReviewTraceQuery:
    def __init__(
        self,
        reviews_repository: ReviewRepository,
        prompts_repository: PromptRepository,
        llm_call_log: LlmCallLog,
    ) -> None:
        self._reviews = reviews_repository
        self._prompts = prompts_repository
        self._llm_calls = llm_call_log

    async def get(self, review_id: UUID) -> ReviewTrace | None:
        review = await self._reviews.get(review_id)
        if review is None:
            return None
        baseline = await self._version(review.baseline_version)
        candidate = await self._version(review.candidate_version)
        return ReviewTrace(
            review=review,
            baseline=baseline,
            candidate=candidate,
            prompt_diff=prompt_diff(baseline, candidate),
            llm_calls=await self._llm_calls.for_review(review_id),
        )

    async def _version(self, version: int | None) -> PromptVersion | None:
        return await self._prompts.get_by_version(version) if version is not None else None


def prompt_diff(baseline: PromptVersion | None, candidate: PromptVersion | None) -> str | None:
    """A unified diff of the instructions, from baseline to candidate."""
    if baseline is None or candidate is None:
        return None
    return "\n".join(
        difflib.unified_diff(
            baseline.instructions.splitlines(),
            candidate.instructions.splitlines(),
            fromfile=f"prompt v{baseline.version}",
            tofile=f"prompt v{candidate.version}",
            lineterm="",
        )
    )
