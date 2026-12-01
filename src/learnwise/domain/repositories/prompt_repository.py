from typing import Protocol
from uuid import UUID

from learnwise.domain.model.prompts import PromptVersion


class PromptRepository(Protocol):
    async def get_active(self) -> PromptVersion | None:
        """Return the currently active prompt version, or None if there is none."""
        ...

    async def get_by_version(self, version: int) -> PromptVersion | None:
        ...

    async def get_by_review(self, review_id: UUID) -> PromptVersion | None:
        """Return the candidate proposed by `review_id`, if one was stored."""
        ...

    async def next_version(self) -> int:
        """The version number to give the next new prompt version."""
        ...

    async def add(self, prompt: PromptVersion) -> None:
        ...

    async def promote(self, candidate_version: int, expected_active_version: int) -> bool:
        """Atomically make `candidate_version` active and retire the current
        active version, but only if the active version is still
        `expected_active_version`. Returns False (and changes nothing) otherwise.
        """
        ...

    async def reject(self, version: int) -> None:
        """Mark a candidate version as rejected."""
        ...
