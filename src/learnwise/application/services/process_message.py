import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from uuid import uuid4

from learnwise.application.clients.llm import (
    LLMClient,
    LlmError,
    LlmInvalidOutputError,
    LlmPurpose,
    LlmTransientError,
)
from learnwise.application.errors import ClassificationFailed, IdempotencyConflict, NoActivePrompt
from learnwise.application.observability import log_event
from learnwise.application.retry import RetryPolicy, retry
from learnwise.application.schemas import ClassificationOutput
from learnwise.domain import Classification, PromptRepository, Sample, SampleRepository

logger = logging.getLogger(__name__)


class ProcessMessageService:
    """Classify a message with the active prompt and store it as a sample."""

    def __init__(
        self,
        prompts_repository: PromptRepository,
        samples_repository: SampleRepository,
        llm_client: LLMClient,
        retry_policy: RetryPolicy = RetryPolicy(),
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._prompts_repository = prompts_repository
        self._samples_repository = samples_repository
        self._llm_client = llm_client
        self._retry_policy = retry_policy
        self._sleep = sleep

    async def process_message(self, message: str, idempotency_key: str | None = None) -> Sample:
        """Classify `message` and store it as a sample.

        With an `idempotency_key`, a repeated call returns the sample stored by
        the first call instead of processing the message again.
        """
        started = time.perf_counter()
        if idempotency_key is not None:
            existing = await self._samples_repository.find(idempotency_key)
            if existing is not None:
                return self._replay(existing, message, idempotency_key)

        # Read the prompt once: this version is the one recorded on the sample,
        # even if another prompt is promoted while the LLM call is running.
        prompt = await self._prompts_repository.get_active()
        if prompt is None:
            log_event(logger, "process.failed", logging.ERROR, code="no_active_prompt")
            raise NoActivePrompt()

        try:
            classification = await self._classify(prompt.instructions, message)
        except ClassificationFailed as exc:
            log_event(
                logger,
                "process.failed",
                logging.WARNING,
                code=type(exc.cause).__name__,
                prompt_version=prompt.version,
                message_chars=len(message),
                duration_ms=_ms_since(started),
            )
            raise
        sample = Sample(
            id=uuid4(),
            input=message,
            output=classification,
            prompt_version=prompt,
            created_at=datetime.now(UTC),
        )
        if idempotency_key is None:
            await self._samples_repository.add(sample)
        else:
            stored = await self._samples_repository.save(sample, idempotency_key)
            if stored.id != sample.id:
                # A concurrent request with the same key stored its sample first.
                return self._replay(stored, message, idempotency_key)
        log_event(
            logger,
            "process.classified",
            sample_id=str(sample.id),
            category=classification.category.value,
            prompt_version=prompt.version,
            message_chars=len(message),
            idempotent=idempotency_key is not None,
            duration_ms=_ms_since(started),
        )
        return sample

    async def _classify(self, instructions: str, message: str) -> Classification:
        try:
            output = await retry(
                lambda: self._llm_client.generate(
                    system_prompt=instructions,
                    user_prompt=message,
                    output_type=ClassificationOutput,
                    purpose=LlmPurpose.CLASSIFY,
                ),
                self._retry_policy,
                is_retryable=_is_retryable,
                sleep=self._sleep,
            )
            return output.to_domain()
        except LlmError as exc:
            raise ClassificationFailed(exc) from exc
        except TimeoutError as exc:
            cause = LlmTransientError(f"no result within {self._retry_policy.total_timeout}s")
            raise ClassificationFailed(cause) from exc

    @staticmethod
    def _replay(existing: Sample, message: str, key: str) -> Sample:
        if existing.input != message:
            log_event(logger, "process.failed", logging.WARNING, code="idempotency_conflict")
            raise IdempotencyConflict(key)
        log_event(logger, "process.replayed", sample_id=str(existing.id))
        return existing


def _is_retryable(exc: Exception) -> bool:
    return isinstance(exc, LlmTransientError | LlmInvalidOutputError)


def _ms_since(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
