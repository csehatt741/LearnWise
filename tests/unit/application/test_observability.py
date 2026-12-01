"""Correlation context, LLM call recording, retry logging and usage statistics."""

import asyncio
import logging
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from learnwise.application import observability
from learnwise.application.clients import (
    LLMClient,
    LlmCall,
    LlmInvalidOutputError,
    LlmOutcome,
    LlmPermanentError,
    LlmPurpose,
    LlmTransientError,
)
from learnwise.application.queries.usage_stats import percentile, summarize
from learnwise.application.retry import RetryPolicy, retry
from learnwise.application.schemas import ClassificationOutput
from tests.application.fakes import InMemoryLlmCallLog, RecordingSleep, ScriptedProvider

# --- context ----------------------------------------------------------------


def test_bind_sets_and_restores_context() -> None:
    assert observability.current() == {}
    with observability.bind(request_id="r1"):
        with observability.bind(review_id=uuid4(), stage="judge"):
            assert set(observability.current()) == {"request_id", "review_id", "stage"}
        assert observability.current() == {"request_id": "r1"}
    assert observability.current() == {}


def test_bind_rejects_unknown_fields() -> None:
    with pytest.raises(KeyError):
        with observability.bind(reqest_id="typo"):
            pass


async def test_context_does_not_leak_between_concurrent_tasks() -> None:
    async def handle(request_id: str) -> str | None:
        with observability.bind(request_id=request_id):
            await asyncio.sleep(0)
            return observability.current().get("request_id")

    assert await asyncio.gather(handle("a"), handle("b")) == ["a", "b"]


# --- LLM call recording -----------------------------------------------------


async def generate(provider: ScriptedProvider, log: InMemoryLlmCallLog) -> ClassificationOutput:
    return await LLMClient(provider, log).generate(
        system_prompt="s", user_prompt="u", output_type=ClassificationOutput, purpose=LlmPurpose.JUDGE
    )


async def test_successful_call_is_recorded_with_context() -> None:
    log = InMemoryLlmCallLog()
    with observability.bind(request_id="req-1", review_id="rev-1", stage="judge"):
        await generate(ScriptedProvider(['{"category": "other"}']), log)

    [call] = log.calls
    assert (call.purpose, call.model, call.outcome) == (LlmPurpose.JUDGE, "scripted", LlmOutcome.OK)
    assert (call.request_id, call.review_id, call.stage) == ("req-1", "rev-1", "judge")
    assert call.latency_ms >= 0
    assert call.error is None


@pytest.mark.parametrize(
    ("reply", "outcome"),
    [
        ('{"category": "weather"}', LlmOutcome.INVALID_OUTPUT),
        (LlmTransientError("503"), LlmOutcome.TRANSIENT_ERROR),
        (LlmPermanentError("400"), LlmOutcome.PERMANENT_ERROR),
    ],
)
async def test_failed_calls_are_recorded_with_their_outcome(reply, outcome: LlmOutcome) -> None:
    log = InMemoryLlmCallLog()
    with pytest.raises((LlmInvalidOutputError, LlmTransientError, LlmPermanentError)):
        await generate(ScriptedProvider([reply]), log)
    [call] = log.calls
    assert call.outcome is outcome
    assert call.model == "scripted"
    assert call.error


async def test_a_broken_call_log_never_fails_the_call(caplog: pytest.LogCaptureFixture) -> None:
    output = await generate(ScriptedProvider(['{"category": "other"}']), InMemoryLlmCallLog(fail=True))
    assert output.category.value == "other"
    assert any(getattr(r, "event", None) == "llm.call.record_failed" for r in caplog.records)


async def test_llm_call_is_logged_as_an_event(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="learnwise")
    await generate(ScriptedProvider(['{"category": "other"}']), InMemoryLlmCallLog())
    [record] = [r for r in caplog.records if getattr(r, "event", None) == "llm.call"]
    assert record.fields["purpose"] == "judge"
    assert record.fields["outcome"] == "ok"


async def test_retry_logs_each_retry(caplog: pytest.LogCaptureFixture) -> None:
    attempts = iter([LlmTransientError("busy"), "done"])

    async def operation() -> str:
        result = next(attempts)
        if isinstance(result, Exception):
            raise result
        return result

    await retry(operation, RetryPolicy(), is_retryable=lambda e: True, sleep=RecordingSleep(), rand=lambda: 0.5)
    [record] = [r for r in caplog.records if getattr(r, "event", None) == "retry"]
    assert record.fields == {"attempt": 1, "max_attempts": 3, "delay_s": 0.1, "error": "LlmTransientError"}


# --- usage statistics -------------------------------------------------------


def call(purpose: LlmPurpose, outcome: LlmOutcome, latency: float, tokens: int = 10) -> LlmCall:
    return LlmCall(
        id=uuid4(),
        at=datetime.now(UTC),
        purpose=purpose,
        model="m",
        outcome=outcome,
        latency_ms=latency,
        input_tokens=tokens,
        output_tokens=tokens // 2,
    )


def test_summarize_groups_by_purpose_and_model() -> None:
    calls = [call(LlmPurpose.CLASSIFY, LlmOutcome.OK, ms) for ms in (10, 20, 30, 40)]
    calls.append(call(LlmPurpose.CLASSIFY, LlmOutcome.TRANSIENT_ERROR, 1000))
    calls.append(call(LlmPurpose.JUDGE, LlmOutcome.OK, 500))

    classify, judge = summarize(calls)
    assert (classify.purpose, classify.calls) == ("classify", 5)
    assert classify.outcomes == {"ok": 4, "transient_error": 1}
    assert classify.error_rate == 0.2
    assert (classify.latency_p50_ms, classify.latency_p95_ms) == (30, 1000)
    assert (classify.input_tokens, classify.output_tokens) == (50, 25)
    assert (judge.purpose, judge.calls, judge.error_rate) == ("judge", 1, 0.0)


def test_percentile_nearest_rank() -> None:
    assert percentile([], 95) == 0.0
    assert percentile([5.0], 50) == 5.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.0
    assert percentile([float(v) for v in range(1, 101)], 95) == 95.0
