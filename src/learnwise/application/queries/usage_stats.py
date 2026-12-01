import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from learnwise.application.clients.llm import LlmCall, LlmCallLog, LlmOutcome
from learnwise.domain import PromptRepository


@dataclass(frozen=True, slots=True)
class LlmUsage:
    """LLM calls of one purpose and model within the window."""

    purpose: str
    model: str
    calls: int
    outcomes: dict[str, int]
    error_rate: float
    latency_p50_ms: float
    latency_p95_ms: float
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True, slots=True)
class UsageStats:
    window_start: datetime
    window_end: datetime
    active_prompt_version: int | None
    llm: list[LlmUsage]


class UsageStatsQuery:
    """Summarises recent LLM usage from the persisted call log, so the numbers
    survive restarts (unlike the in-memory Prometheus counters)."""

    def __init__(self, llm_call_log: LlmCallLog, prompts_repository: PromptRepository) -> None:
        self._llm_calls = llm_call_log
        self._prompts = prompts_repository

    async def get(self, window: timedelta) -> UsageStats:
        end = datetime.now(UTC)
        start = end - window
        calls = await self._llm_calls.since(start)
        active = await self._prompts.get_active()
        return UsageStats(
            window_start=start,
            window_end=end,
            active_prompt_version=active.version if active else None,
            llm=summarize(calls),
        )


def summarize(calls: list[LlmCall]) -> list[LlmUsage]:
    groups: dict[tuple[str, str], list[LlmCall]] = defaultdict(list)
    for call in calls:
        groups[(call.purpose.value, call.model)].append(call)
    usage = []
    for (purpose, model), group in sorted(groups.items()):
        outcomes = Counter(call.outcome.value for call in group)
        latencies = sorted(call.latency_ms for call in group)
        usage.append(
            LlmUsage(
                purpose=purpose,
                model=model,
                calls=len(group),
                outcomes=dict(sorted(outcomes.items())),
                error_rate=round(1 - outcomes[LlmOutcome.OK.value] / len(group), 4),
                latency_p50_ms=percentile(latencies, 50),
                latency_p95_ms=percentile(latencies, 95),
                input_tokens=sum(call.input_tokens or 0 for call in group),
                output_tokens=sum(call.output_tokens or 0 for call in group),
            )
        )
    return usage


def percentile(sorted_values: list[float], p: float) -> float:
    """Nearest-rank percentile of already sorted values."""
    if not sorted_values:
        return 0.0
    rank = max(1, math.ceil(p / 100 * len(sorted_values)))
    return sorted_values[rank - 1]
