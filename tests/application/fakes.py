"""In-memory fakes for the application layer's client and repository interfaces."""

import asyncio
from collections.abc import Callable

from learnwise.domain import Classification, PromptVersion, Sample

HANG = object()
"""Classifier outcome that never completes (to exercise timeouts)."""


class ScriptedClassifier:
    """Returns (or raises) the scripted outcomes in order, one per call."""

    def __init__(
        self,
        outcomes: list[Classification | Exception | object],
        on_call: Callable[[], None] | None = None,
    ) -> None:
        self._outcomes = list(outcomes)
        self._on_call = on_call
        self.calls: list[tuple[str, str]] = []

    async def classify(self, instructions: str, message: str) -> Classification:
        self.calls.append((instructions, message))
        if self._on_call is not None:
            self._on_call()
        outcome = self._outcomes.pop(0)
        if outcome is HANG:
            await asyncio.Event().wait()
        if isinstance(outcome, Exception):
            raise outcome
        assert isinstance(outcome, Classification)
        return outcome


class InMemoryPromptRepository:
    def __init__(self, active: PromptVersion | None = None) -> None:
        self.active = active

    async def get_active(self) -> PromptVersion | None:
        return self.active


class InMemorySampleRepository:
    def __init__(self) -> None:
        self.samples: list[Sample] = []

    async def add(self, sample: Sample) -> None:
        self.samples.append(sample)


class InMemoryIdempotencyStore:
    """Stores keyed samples in the shared sample repository, like the real
    adapter will store them in the same table."""

    def __init__(self, samples: InMemorySampleRepository) -> None:
        self._samples = samples
        self._by_key: dict[str, Sample] = {}

    def put(self, key: str, sample: Sample) -> None:
        """Synchronous insert, for simulating a concurrent request that won."""
        self._by_key[key] = sample
        self._samples.samples.append(sample)

    async def find(self, key: str) -> Sample | None:
        return self._by_key.get(key)

    async def save(self, key: str, sample: Sample) -> Sample:
        if key not in self._by_key:
            self.put(key, sample)
        return self._by_key[key]


class RecordingSleep:
    """Replaces asyncio.sleep: records requested delays and returns at once."""

    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)
