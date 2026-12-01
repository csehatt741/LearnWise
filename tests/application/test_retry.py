import asyncio

import pytest

from learnwise.application.retry import RetryPolicy, retry
from tests.application.fakes import RecordingSleep


class Transient(Exception):
    def __init__(self, retry_after: float | None = None) -> None:
        super().__init__("transient")
        self.retry_after = retry_after


class Permanent(Exception):
    pass


def is_transient(exc: Exception) -> bool:
    return isinstance(exc, Transient)


def failing_then(result: str, failures: list[Exception]):
    calls = {"n": 0}

    async def operation() -> str:
        calls["n"] += 1
        if failures:
            raise failures.pop(0)
        return result

    return operation, calls


def test_backoff_grows_exponentially_and_is_capped() -> None:
    policy = RetryPolicy(base_delay=0.2, max_delay=1.0)
    full = lambda: 1.0  # noqa: E731 - disable jitter: take the upper bound
    assert [policy.backoff(n, full) for n in (1, 2, 3, 4)] == [0.2, 0.4, 0.8, 1.0]


def test_backoff_jitter_stays_within_bounds() -> None:
    policy = RetryPolicy(base_delay=0.2, max_delay=1.0)
    assert policy.backoff(3, lambda: 0.0) == 0.0
    assert policy.backoff(3, lambda: 0.5) == pytest.approx(0.4)


async def test_returns_first_success_without_sleeping() -> None:
    sleep = RecordingSleep()
    operation, calls = failing_then("ok", [])
    assert await retry(operation, RetryPolicy(), is_retryable=is_transient, sleep=sleep) == "ok"
    assert calls["n"] == 1
    assert sleep.delays == []


async def test_retries_retryable_errors_with_backoff() -> None:
    sleep = RecordingSleep()
    operation, calls = failing_then("ok", [Transient(), Transient()])
    result = await retry(
        operation,
        RetryPolicy(max_attempts=3, base_delay=0.2),
        is_retryable=is_transient,
        sleep=sleep,
        rand=lambda: 1.0,
    )
    assert result == "ok"
    assert calls["n"] == 3
    assert sleep.delays == [0.2, 0.4]


async def test_uses_retry_after_when_given() -> None:
    sleep = RecordingSleep()
    operation, _ = failing_then("ok", [Transient(retry_after=7.0)])
    await retry(operation, RetryPolicy(), is_retryable=is_transient, sleep=sleep)
    assert sleep.delays == [7.0]


async def test_does_not_retry_non_retryable_errors() -> None:
    sleep = RecordingSleep()
    operation, calls = failing_then("ok", [Permanent()])
    with pytest.raises(Permanent):
        await retry(operation, RetryPolicy(), is_retryable=is_transient, sleep=sleep)
    assert calls["n"] == 1
    assert sleep.delays == []


async def test_reraises_last_error_when_attempts_run_out() -> None:
    operation, calls = failing_then("ok", [Transient(), Transient(), Transient()])
    with pytest.raises(Transient):
        await retry(
            operation, RetryPolicy(max_attempts=3), is_retryable=is_transient, sleep=RecordingSleep()
        )
    assert calls["n"] == 3


async def test_total_timeout_bounds_the_whole_call() -> None:
    async def hang() -> str:
        await asyncio.Event().wait()
        return "never"

    with pytest.raises(TimeoutError):
        await retry(hang, RetryPolicy(total_timeout=0.01), is_retryable=is_transient)
