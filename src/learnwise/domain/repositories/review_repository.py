from typing import Protocol
from uuid import UUID

from learnwise.domain.model.reviews import Review, ReviewItem


class ReviewRepository(Protocol):
    async def add(self, review: Review) -> None:
        ...

    async def save(self, review: Review) -> None:
        """Persist the current state of an existing review."""
        ...

    async def get(self, review_id: UUID) -> Review | None:
        ...

    async def list_unfinished(self) -> list[Review]:
        """Queued and running reviews, oldest first."""
        ...

    async def list_earlier_items(self, exclude_review_id: UUID, limit: int) -> list[ReviewItem]:
        """Most recent judged items of reviews other than `exclude_review_id`."""
        ...
