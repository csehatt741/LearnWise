from typing import Protocol

from learnwise.domain.model.samples import Sample


class SampleRepository(Protocol):
    async def add(self, sample: Sample) -> None:
        """Store a processed sample."""
        ...

    async def list_unreviewed(self, limit: int) -> list[Sample]:
        """Most recent samples, newest first, that are not part of any review."""
        ...
