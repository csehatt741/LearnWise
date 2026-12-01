"""In-memory fakes for the application layer's client and repository interfaces."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from learnwise.domain import PromptVersion, Sample

HANG = object()
"""Provider outcome that never completes (to exercise timeouts)."""


@dataclass(frozen=True)
class ProviderCall:
    system_prompt: str
    user_prompt: str
    json_schema: dict[str, Any]


class ScriptedProvider:
    """LLMProvider fake: returns the scripted raw replies (or raises the
    scripted exceptions) in order, one per call."""

    def __init__(
        self,
        outcomes: list[str | Exception | object],
        on_call: Callable[[], None] | None = None,
    ) -> None:
        self._outcomes = list(outcomes)
        self._on_call = on_call
        self.calls: list[ProviderCall] = []

    async def generate_structured(
        self, *, system_prompt: str, user_prompt: str, json_schema: dict[str, Any]
    ) -> str:
        self.calls.append(ProviderCall(system_prompt, user_prompt, json_schema))
        if self._on_call is not None:
            self._on_call()
        outcome = self._outcomes.pop(0)
        if outcome is HANG:
            await asyncio.Event().wait()
        if isinstance(outcome, Exception):
            raise outcome
        assert isinstance(outcome, str)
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
