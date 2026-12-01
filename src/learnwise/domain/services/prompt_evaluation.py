from collections.abc import Mapping
from uuid import UUID

from learnwise.domain.model.classification import Classification


class PromptEvaluationService:
    """Scores a prompt's predictions against the judge's expected answers and
    decides whether a candidate prompt may replace the current one.

    Pure domain logic: the application layer gathers predictions (by running
    the LLM) and expected answers (from judgments), then asks this service.
    """

    def accuracy(
        self,
        predictions: Mapping[UUID, Classification],
        expected: Mapping[UUID, Classification],
    ) -> float:
        """Share of `expected` samples whose prediction matches exactly.

        A sample with no prediction counts as wrong.
        """
        if not expected:
            raise ValueError("accuracy needs at least one expected sample")
        hits = sum(1 for sid, exp in expected.items() if predictions.get(sid) == exp)
        return hits / len(expected)

    def should_promote(self, baseline_score: float, candidate_score: float) -> bool:
        """Promote only if the candidate does not perform worse than the baseline."""
        return candidate_score >= baseline_score
