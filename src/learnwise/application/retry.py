import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay: float = 0.2
    max_delay: float = 2.0
    total_timeout: float = 15.0

    def backoff(self, attempt: int, rand: Callable[[], float] = random.random) -> float:
        """Delay after failed attempt number `attempt` (1-based): exponential
        backoff with full jitter, capped at `max_delay`."""
        return rand() * min(self.max_delay, self.base_delay * 2 ** (attempt - 1))


async def retry[T](
    operation: Callable[[], Awaitable[T]],
    policy: RetryPolicy,
    *,
    is_retryable: Callable[[Exception], bool],
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    rand: Callable[[], float] = random.random,
) -> T:
    """Run `operation` until it succeeds, fails with an error that is not
    retryable, or runs out of attempts; the last error is re-raised.

    If the error has a `retry_after` attribute (seconds), that delay is used
    instead of the backoff. The whole call, sleeps included, is bounded by
    `policy.total_timeout`; exceeding it raises `TimeoutError`.
    Cancellation is never retried.
    """
    async with asyncio.timeout(policy.total_timeout):
        attempt = 0
        while True:
            attempt += 1
            try:
                return await operation()
            except Exception as exc:
                if attempt >= policy.max_attempts or not is_retryable(exc):
                    raise
                retry_after = getattr(exc, "retry_after", None)
                delay = retry_after if retry_after is not None else policy.backoff(attempt, rand)
                await sleep(delay)
