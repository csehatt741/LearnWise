from typing import Protocol

from learnwise.domain.model.prompts import PromptVersion


class PromptRepository(Protocol):
    async def get_active(self) -> PromptVersion | None:
        """Return the currently active prompt version, or None if there is none."""
        ...
