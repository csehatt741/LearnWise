from collections.abc import Callable
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from learnwise.application.clients import (
    LLMClient,
    LlmInvalidOutputError,
    LlmPermanentError,
    LlmTransientError,
)
from learnwise.application.errors import ClassificationFailed, IdempotencyConflict, NoActivePrompt
from learnwise.application.retry import RetryPolicy
from learnwise.application.services import ProcessMessageService
from learnwise.domain import Category, Classification, PromptStatus, PromptVersion, Sample
from tests.application.fakes import (
    HANG,
    InMemoryIdempotencyStore,
    InMemoryPromptRepository,
    InMemorySampleRepository,
    RecordingSleep,
    ScriptedProvider,
)

QUESTION = "Who won the Champions League final in 2024?"
MATCH = Classification(Category.MATCH_RESULT)
MATCH_REPLY = '{"category": "match_result"}'  # raw provider reply
PROMPT = PromptVersion(
    id=uuid4(),
    version=4,
    instructions="Classify football questions.",
    parent_version=3,
    reason="seed",
    review_id=None,
    status=PromptStatus.ACTIVE,
    created_at=datetime(2026, 12, 1, tzinfo=UTC),
)


def stored_sample(message: str = QUESTION) -> Sample:
    return Sample(
        id=uuid4(),
        input=message,
        output=Classification(Category.OTHER),
        prompt_version=1,
        created_at=datetime(2026, 11, 30, tzinfo=UTC),
    )


class Harness:
    def __init__(
        self,
        outcomes: list,
        prompt: PromptVersion | None = PROMPT,
        on_call: Callable[["Harness"], None] | None = None,
        **policy,
    ) -> None:
        self.prompts = InMemoryPromptRepository(prompt)
        self.samples = InMemorySampleRepository()
        self.idempotency = InMemoryIdempotencyStore(self.samples)
        self.provider = ScriptedProvider(
            outcomes, on_call=(lambda: on_call(self)) if on_call else None
        )
        self.sleep = RecordingSleep()
        self.service = ProcessMessageService(
            self.prompts,
            self.samples,
            self.idempotency,
            LLMClient(self.provider),
            retry_policy=RetryPolicy(**{"max_attempts": 3, **policy}),
            sleep=self.sleep,
        )

    async def run(self, message: str = QUESTION, key: str | None = None) -> Sample:
        return await self.service.process_message(message, idempotency_key=key)


async def test_classifies_with_active_prompt_and_stores_sample() -> None:
    h = Harness([MATCH_REPLY])
    sample = await h.run(key="k1")

    assert sample.input == QUESTION
    assert sample.output == MATCH
    assert sample.prompt_version == PROMPT.version
    assert sample.id is not None
    assert sample.created_at.tzinfo is UTC
    [call] = h.provider.calls
    assert (call.system_prompt, call.user_prompt) == (PROMPT.instructions, QUESTION)
    assert h.samples.samples == [sample]


async def test_works_without_idempotency_key() -> None:
    h = Harness([MATCH_REPLY, MATCH_REPLY])
    first = await h.run()
    second = await h.run()
    assert first.id != second.id
    assert len(h.samples.samples) == 2


async def test_same_key_replays_stored_sample_without_llm_call() -> None:
    h = Harness([MATCH_REPLY])
    first = await h.run(key="k1")
    again = await h.run(key="k1")

    assert again == first
    assert len(h.provider.calls) == 1
    assert len(h.samples.samples) == 1


async def test_same_key_with_different_message_conflicts() -> None:
    h = Harness([MATCH_REPLY])
    await h.run(key="k1")
    with pytest.raises(IdempotencyConflict):
        await h.run(message="Where does Arsenal play?", key="k1")
    assert len(h.provider.calls) == 1


async def test_concurrent_duplicate_returns_the_sample_stored_first() -> None:
    winner = stored_sample()
    # Simulates another request with the same key finishing during our LLM call.
    h = Harness([MATCH_REPLY], on_call=lambda h: h.idempotency.put("k1", winner))

    sample = await h.run(key="k1")

    assert sample == winner
    assert h.samples.samples == [winner]


async def test_concurrent_duplicate_with_different_message_conflicts() -> None:
    h = Harness(
        [MATCH_REPLY], on_call=lambda h: h.idempotency.put("k1", stored_sample("other question"))
    )

    with pytest.raises(IdempotencyConflict):
        await h.run(key="k1")


async def test_no_active_prompt() -> None:
    h = Harness([MATCH_REPLY], prompt=None)
    with pytest.raises(NoActivePrompt):
        await h.run()
    assert h.provider.calls == []


async def test_transient_error_is_retried_then_succeeds() -> None:
    h = Harness([LlmTransientError("503"), MATCH_REPLY])
    sample = await h.run()
    assert sample.output == MATCH
    assert len(h.provider.calls) == 2
    assert len(h.sleep.delays) == 1


async def test_rate_limit_retry_after_is_respected() -> None:
    h = Harness([LlmTransientError("429", retry_after=3.0), MATCH_REPLY])
    await h.run()
    assert h.sleep.delays == [3.0]


async def test_invalid_output_is_retried() -> None:
    h = Harness(['{"category": "weather"}', MATCH_REPLY])
    sample = await h.run()
    assert sample.output == MATCH
    assert len(h.provider.calls) == 2


async def test_persistently_invalid_output_fails_without_storing() -> None:
    h = Harness(["not json", '{"category": "weather"}', "{}"])
    with pytest.raises(ClassificationFailed) as info:
        await h.run()
    assert isinstance(info.value.cause, LlmInvalidOutputError)
    assert len(h.provider.calls) == 3
    assert h.samples.samples == []


async def test_permanent_error_is_not_retried() -> None:
    error = LlmPermanentError("400 bad request")
    h = Harness([error, MATCH_REPLY])
    with pytest.raises(ClassificationFailed) as info:
        await h.run()
    assert info.value.cause is error
    assert len(h.provider.calls) == 1
    assert h.samples.samples == []


async def test_gives_up_after_max_attempts() -> None:
    last = LlmTransientError("timeout 3")
    h = Harness([LlmTransientError("timeout 1"), LlmTransientError("timeout 2"), last])
    with pytest.raises(ClassificationFailed) as info:
        await h.run(key="k1")
    assert info.value.cause is last
    assert len(h.provider.calls) == 3
    assert h.samples.samples == []


async def test_total_timeout_fails_the_request() -> None:
    h = Harness([HANG], total_timeout=0.01)
    with pytest.raises(ClassificationFailed) as info:
        await h.run()
    assert isinstance(info.value.cause, LlmTransientError)
    assert h.samples.samples == []


async def test_failed_request_can_be_retried_with_same_key() -> None:
    h = Harness([LlmPermanentError("refused"), MATCH_REPLY])
    with pytest.raises(ClassificationFailed):
        await h.run(key="k1")
    sample = await h.run(key="k1")
    assert sample.output == MATCH
    assert len(h.provider.calls) == 2
    assert h.samples.samples == [sample]
