from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from uuid import UUID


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
    parent_version: int | None
    reason: str
    review_id: UUID | None
    status: PromptStatus
    created_at: datetime
