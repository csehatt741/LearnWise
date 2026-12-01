from pydantic import BaseModel, ConfigDict

from learnwise.domain import Category, Classification


class ClassificationOutput(BaseModel):
    """Structured output of the classifier LLM: mirrors the domain
    `Classification`, which stays free of pydantic."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    category: Category

    def to_domain(self) -> Classification:
        return Classification(category=self.category)
