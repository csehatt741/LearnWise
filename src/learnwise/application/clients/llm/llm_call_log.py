from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Protocol
from uuid import UUID


class LlmPurpose(StrEnum):
    CLASSIFY = "classify"  # POST /process
    JUDGE = "judge"  # a review grades a sample
    PROPOSE = "propose"  # a review writes a candidate prompt
    EVALUATE = "evaluate"  # a review scores baseline and candidate prompts


class LlmOutcome(StrEnum):
    OK = "ok"
    TRANSIENT_ERROR = "transient_error"
    INVALID_OUTPUT = "invalid_output"
    PERMANENT_ERROR = "permanent_error"


@dataclass(frozen=True, slots=True)
class LlmCall:
    """One attempt to get structured output from an LLM (each retry is its own call)."""

    id: UUID
    at: datetime
    purpose: LlmPurpose
    model: str
    outcome: LlmOutcome
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None
    request_id: str | None = None
    review_id: str | None = None
    stage: str | None = None


class LlmCallLog(Protocol):
    """Where LLM calls are recorded, for tracing and usage statistics."""

    async def record(self, call: LlmCall) -> None: ...

    async def for_review(self, review_id: UUID) -> list[LlmCall]:
        """Calls made while working on a review, oldest first."""
        ...

    async def for_request(self, request_id: str) -> list[LlmCall]:
        """Calls made while handling an HTTP request, oldest first."""
        ...

    async def since(self, at: datetime) -> list[LlmCall]:
        """Calls made at or after `at`, oldest first."""
        ...


class NullLlmCallLog:
    """Records nothing; for code and tests that do not need call history."""

    async def record(self, call: LlmCall) -> None:
        return None

    async def for_review(self, review_id: UUID) -> list[LlmCall]:
        return []

    async def for_request(self, request_id: str) -> list[LlmCall]:
        return []

    async def since(self, at: datetime) -> list[LlmCall]:
        return []
