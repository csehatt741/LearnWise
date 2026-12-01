from typing import Protocol

from learnwise.domain import Sample


class IdempotencyStore(Protocol):
    """Remembers which sample was produced for a caller-supplied idempotency key,
    so a retried request returns the original result instead of a new one."""

    async def find(self, key: str) -> Sample | None:
        """Return the sample stored under `key`, or None."""
        ...

    async def save(self, key: str, sample: Sample) -> Sample:
        """Atomically store `sample` under `key`, unless the key is already used.

        Returns the sample stored under `key`: `sample` itself, or the one
        stored earlier (e.g. by a concurrent request with the same key).
        """
        ...
