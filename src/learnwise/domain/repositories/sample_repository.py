from typing import Protocol

from learnwise.domain.model.samples import Sample


class SampleRepository(Protocol):
    async def add(self, sample: Sample) -> None:
        """Store a processed sample."""
        ...
