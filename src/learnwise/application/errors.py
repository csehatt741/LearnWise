from uuid import UUID

from learnwise.application.clients.llm.errors import LlmError


class ApplicationError(Exception):
    """Base class for errors raised by application services."""


class NoActivePrompt(ApplicationError):
    """No prompt version is active, so nothing can be processed."""

    def __init__(self) -> None:
        super().__init__("no active prompt version")


class IdempotencyConflict(ApplicationError):
    """An idempotency key was reused with a different message."""

    def __init__(self, key: str) -> None:
        super().__init__(f"idempotency key {key!r} was already used for a different message")
        self.key = key


class ReviewNotFound(ApplicationError):
    """No review with the given id exists."""

    def __init__(self, review_id: UUID) -> None:
        super().__init__(f"review {review_id} not found")
        self.review_id = review_id


class ClassificationFailed(ApplicationError):
    """The LLM could not produce a classification, after any retries."""

    def __init__(self, cause: LlmError) -> None:
        super().__init__(f"classification failed: {cause}")
        self.cause = cause
