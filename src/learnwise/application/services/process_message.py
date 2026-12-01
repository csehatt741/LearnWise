import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from uuid import uuid4

from learnwise.application.clients.idempotency import IdempotencyStore
from learnwise.application.clients.llm import (
    LLMClient,
    LlmError,
    LlmInvalidOutputError,
    LlmTransientError,
)
from learnwise.application.errors import ClassificationFailed, IdempotencyConflict, NoActivePrompt
from learnwise.application.retry import RetryPolicy, retry
from learnwise.application.schemas import ClassificationOutput
from learnwise.domain import Classification, PromptRepository, Sample, SampleRepository


class ProcessMessageService:
    """Classify a message with the active prompt and store it as a sample."""

    def __init__(
        self,
        prompts_repository: PromptRepository,
        samples_repository: SampleRepository,
        idempotency: IdempotencyStore,
        llm_client: LLMClient,
        retry_policy: RetryPolicy = RetryPolicy(),
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._prompts_repository = prompts_repository
        self._samples_repository = samples_repository
        self._idempotency = idempotency
        self._llm_client = llm_client
        self._retry_policy = retry_policy
        self._sleep = sleep

    async def process_message(self, message: str, idempotency_key: str | None = None) -> Sample:
        """Classify `message` and store it as a sample.

        With an `idempotency_key`, a repeated call returns the sample stored by
        the first call instead of processing the message again.
        """
        if idempotency_key is not None:
            existing = await self._idempotency.find(idempotency_key)
            if existing is not None:
                return self._replay(existing, message, idempotency_key)

        # Read the prompt once: this version is the one recorded on the sample,
        # even if another prompt is promoted while the LLM call is running.
        prompt = await self._prompts_repository.get_active()
        if prompt is None:
            raise NoActivePrompt()

        classification = await self._classify(prompt.instructions, message)
        sample = Sample(
            id=uuid4(),
            input=message,
            output=classification,
            prompt_version=prompt.version,
            created_at=datetime.now(UTC),
        )
        if idempotency_key is None:
            await self._samples_repository.add(sample)
            return sample

        stored = await self._idempotency.save(idempotency_key, sample)
        if stored.id != sample.id:
            # A concurrent request with the same key stored its sample first.
            return self._replay(stored, message, idempotency_key)
        return sample

    async def _classify(self, instructions: str, message: str) -> Classification:
        try:
            output = await retry(
                lambda: self._llm_client.generate(
                    system_prompt=instructions, user_prompt=message, output_type=ClassificationOutput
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
            raise IdempotencyConflict(key)
        return existing


def _is_retryable(exc: Exception) -> bool:
    return isinstance(exc, LlmTransientError | LlmInvalidOutputError)
