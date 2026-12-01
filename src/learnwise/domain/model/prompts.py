from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING
from uuid import UUID

if TYPE_CHECKING:  # reviews -> samples -> prompts would be an import cycle
    from learnwise.domain.model.reviews import Review


class PromptStatus(StrEnum):
    CANDIDATE = "candidate"
    ACTIVE = "active"
    RETIRED = "retired"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class PromptVersion:
    """An immutable prompt version. A change is a new version, so the list of
    versions (with parent and reason) is the change history."""

    id: UUID
    version: int
    instructions: str
    parent_version: "PromptVersion | None"
    reason: str
    review: "Review | None"
    status: PromptStatus
    created_at: datetime
