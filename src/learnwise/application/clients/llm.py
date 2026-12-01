from typing import Protocol

from learnwise.domain import Classification


class LlmError(Exception):
    """Base class for LLM client failures. Adapters translate provider/SDK
    errors into one of the subclasses so callers can decide how to react."""


class LlmTransientError(LlmError):
    """Temporary failure worth retrying: timeout, connection error, 5xx, 429."""

    def __init__(self, message: str = "", retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class LlmInvalidOutputError(LlmError):
    """The response did not match the expected structured output."""


class LlmPermanentError(LlmError):
    """The provider rejected the request; retrying will not help."""


class LLMClient(Protocol):
    async def classify(self, instructions: str, message: str) -> Classification:
        """Classify `message` using `instructions` as the system prompt.

        Raises an `LlmError` subclass on failure.
        """
        ...
