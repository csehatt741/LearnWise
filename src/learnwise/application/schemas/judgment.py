from pydantic import BaseModel, ConfigDict, Field

from learnwise.domain import Category, Classification, Judgment, Verdict


class JudgmentOutput(BaseModel):
    """Structured output of the judge LLM for one sample."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: Verdict
    expected_category: Category
    rationale: str = Field(max_length=500)

    def to_domain(self) -> Judgment:
        return Judgment(
            verdict=self.verdict,
            expected=Classification(category=self.expected_category),
            rationale=self.rationale,
        )
