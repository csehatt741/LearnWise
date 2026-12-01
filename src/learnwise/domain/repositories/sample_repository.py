from typing import Protocol

from learnwise.domain.model.samples import Sample


class SampleRepository(Protocol):
    """Stores processed samples.

    `find` and `save` support idempotent processing: a sample can be stored
    under a caller-supplied key, so a retried request returns the original
    sample instead of producing a new one.
    """

    async def add(self, sample: Sample) -> None:
        """Store a processed sample."""
        ...

    async def list_unreviewed(self, limit: int) -> list[Sample]:
        """Most recent samples, newest first, that are not part of any review."""
        ...

    async def find(self, idempotency_key: str) -> Sample | None:
        """Return the sample stored under `idempotency_key`, or None."""
        ...

    async def save(self, sample: Sample, idempotency_key: str) -> Sample:
        """Atomically store `sample` under `idempotency_key`, unless the key is already used.

        Returns the sample stored under the key: `sample` itself, or the one
        stored earlier (e.g. by a concurrent request with the same key).
        """
        ...
