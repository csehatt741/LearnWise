from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from learnwise.domain.model.classification import Classification
from learnwise.domain.model.prompts import PromptVersion


@dataclass(frozen=True, slots=True)
class Sample:
    """A successfully processed message and the prompt version that produced it."""

    id: UUID
    input: str
    output: Classification
    prompt_version: PromptVersion
    created_at: datetime
