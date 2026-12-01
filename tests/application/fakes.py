"""In-memory fakes for the application layer's client and repository interfaces."""

import asyncio
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any
from uuid import UUID

from learnwise.application.clients.llm import LlmCall, LlmReply
from learnwise.domain import PromptStatus, PromptVersion, Review, ReviewItem, ReviewStage, Sample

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

    model = "scripted"

    async def generate_structured(
        self, *, system_prompt: str, user_prompt: str, json_schema: dict[str, Any]
    ) -> LlmReply:
        self.calls.append(ProviderCall(system_prompt, user_prompt, json_schema))
        if self._on_call is not None:
            self._on_call()
        outcome = self._outcomes.pop(0)
        if outcome is HANG:
            await asyncio.Event().wait()
        if isinstance(outcome, Exception):
            raise outcome
        assert isinstance(outcome, str)
        return LlmReply(content=outcome, model=self.model)


class Crash(Exception):
    """Simulates the process dying: not an LLM error, so nothing handles it."""


class InMemoryPromptRepository:
    """`after` holds optional hooks run after a method completes, e.g.
    `after["add"] = raise_crash` simulates a crash right after a write."""

    def __init__(self, *prompts: PromptVersion | None) -> None:
        self.prompts: dict[int, PromptVersion] = {p.version: p for p in prompts if p is not None}
        self.after: dict[str, Callable[[], None]] = {}

    def _hook(self, name: str) -> None:
        if name in self.after:
            self.after.pop(name)()

    async def get_active(self) -> PromptVersion | None:
        return next((p for p in self.prompts.values() if p.status is PromptStatus.ACTIVE), None)

    async def get_by_version(self, version: int) -> PromptVersion | None:
        return self.prompts.get(version)

    async def get_by_review(self, review_id: UUID) -> PromptVersion | None:
        return next((p for p in self.prompts.values() if p.review is not None and p.review.id == review_id), None)

    async def next_version(self) -> int:
        return max(self.prompts, default=0) + 1

    async def add(self, prompt: PromptVersion) -> None:
        self.prompts[prompt.version] = prompt
        self._hook("add")

    async def promote(self, candidate_version: int, expected_active_version: int) -> bool:
        active = await self.get_active()
        if active is None or active.version != expected_active_version:
            return False
        self.prompts[active.version] = replace(active, status=PromptStatus.RETIRED)
        candidate = self.prompts[candidate_version]
        self.prompts[candidate_version] = replace(candidate, status=PromptStatus.ACTIVE)
        self._hook("promote")
        return True

    async def reject(self, version: int) -> None:
        self.prompts[version] = replace(self.prompts[version], status=PromptStatus.REJECTED)


class InMemoryReviewRepository:
    """Stores copies, like a database: changes to a Review object are only
    visible after `save`, so a simulated crash loses unsaved work."""

    def __init__(self) -> None:
        self.reviews: dict[UUID, Review] = {}

    async def add(self, review: Review) -> None:
        self.reviews[review.id] = deepcopy(review)

    async def save(self, review: Review) -> None:
        assert review.id in self.reviews
        self.reviews[review.id] = deepcopy(review)

    async def get(self, review_id: UUID) -> Review | None:
        review = self.reviews.get(review_id)
        return deepcopy(review) if review is not None else None

    async def list_unfinished(self) -> list[Review]:
        unfinished = [r for r in self.reviews.values() if not r.is_finished]
        return [deepcopy(r) for r in sorted(unfinished, key=lambda r: r.created_at)]

    async def list_earlier_items(self, exclude_review_id: UUID, limit: int) -> list[ReviewItem]:
        others = sorted(
            (r for r in self.reviews.values() if r.id != exclude_review_id),
            key=lambda r: r.created_at,
            reverse=True,
        )
        return [i for r in others for i in reversed(r.items) if i.is_judged][:limit]


class InMemorySampleRepository:
    def __init__(self, reviews: InMemoryReviewRepository | None = None) -> None:
        self.samples: list[Sample] = []
        self._reviews = reviews
        self._by_key: dict[str, Sample] = {}

    async def add(self, sample: Sample) -> None:
        self.samples.append(sample)

    async def list_unreviewed(self, limit: int) -> list[Sample]:
        reviews = self._reviews.reviews.values() if self._reviews else []
        reviewed = {i.sample.id for r in reviews for i in r.items}
        unreviewed = [s for s in self.samples if s.id not in reviewed]
        return sorted(unreviewed, key=lambda s: s.created_at, reverse=True)[:limit]

    def put(self, sample: Sample, idempotency_key: str) -> None:
        """Synchronous keyed insert, for simulating a concurrent request that won."""
        self._by_key[idempotency_key] = sample
        self.samples.append(sample)

    async def find(self, idempotency_key: str) -> Sample | None:
        return self._by_key.get(idempotency_key)

    async def save(self, sample: Sample, idempotency_key: str) -> Sample:
        if idempotency_key not in self._by_key:
            self.put(sample, idempotency_key)
        return self._by_key[idempotency_key]


class RecordingSleep:
    """Replaces asyncio.sleep: records requested delays and returns at once."""

    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


class RecordingScheduler:
    """JobScheduler fake: records jobs instead of running them in the background.

    `drain` runs them one at a time (including the ones they schedule), like the
    real scheduler's worker. A new instance per "process" loses queued jobs,
    like a crash does.
    """

    def __init__(self) -> None:
        self.jobs: list[tuple[UUID, ReviewStage]] = []
        self.history: list[tuple[UUID, ReviewStage]] = []

    def schedule_review(self, review: Review) -> None:
        job = (review.id, review.stage)
        self.jobs.append(job)
        self.history.append(job)

    async def drain(self, run_stage: Callable[[UUID, ReviewStage], Awaitable[None]]) -> None:
        while self.jobs:
            review_id, stage = self.jobs.pop(0)
            await run_stage(review_id, stage)


class InMemoryLlmCallLog:
    """LlmCallLog fake: keeps recorded calls in a list."""

    def __init__(self, fail: bool = False) -> None:
        self.calls: list[LlmCall] = []
        self._fail = fail

    async def record(self, call: LlmCall) -> None:
        if self._fail:
            raise RuntimeError("call log is down")
        self.calls.append(call)

    async def for_review(self, review_id: UUID) -> list[LlmCall]:
        return [c for c in self.calls if c.review_id == str(review_id)]

    async def for_request(self, request_id: str) -> list[LlmCall]:
        return [c for c in self.calls if c.request_id == request_id]

    async def since(self, at: datetime) -> list[LlmCall]:
        return [c for c in self.calls if c.at >= at]
