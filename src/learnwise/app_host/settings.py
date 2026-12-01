import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from learnwise.app_host.logging_config import LogFormat
from learnwise.application.retry import RetryPolicy
from learnwise.application.services import ReviewSettings
from learnwise.infrastructure.llm import DEFAULT_OLLAMA_URL, FaultInjection, Think

DEFAULT_DATABASE_PATH = "learnwise.db"
DEFAULT_CLASSIFIER_MODEL = "qwen3:1.7b"
DEFAULT_JUDGE_MODEL = "qwen3:1.7b"
DEFAULT_LLM_TIMEOUT_SECONDS = 120.0
DEFAULT_PROCESS_TIMEOUT_SECONDS = 60.0

LlmProviderName = Literal["none", "ollama", "fake"]


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime configuration, read from the environment by `from_env`.

    | Variable                           | Default                    | Meaning                                    |
    |------------------------------------|----------------------------|--------------------------------------------|
    | LEARNWISE_DATABASE_PATH            | learnwise.db               | SQLite file                                |
    | LEARNWISE_LLM_PROVIDER             | none                       | `ollama`, `fake` (no LLM needed), or `none` |
    | LEARNWISE_OLLAMA_URL               | http://localhost:11434     | Ollama server                              |
    | LEARNWISE_CLASSIFIER_MODEL         | qwen3:1.7b                 | classifies messages, evaluates candidates  |
    | LEARNWISE_JUDGE_MODEL              | qwen3:1.7b                 | judges samples and proposes prompts        |
    | LEARNWISE_CLASSIFIER_THINK         | false                      | thinking: true/false/low/medium/high       |
    | LEARNWISE_JUDGE_THINK              | (model default)            | thinking for the judge                     |
    | LEARNWISE_LLM_TIMEOUT              | 120                        | seconds per LLM request                    |
    | LEARNWISE_PROCESS_TIMEOUT          | 60                         | seconds for /process's LLM work, retries included |
    | LEARNWISE_FAKE_FAILURE_RATE        | 0                          | fake LLM: share of calls failing (outage)  |
    | LEARNWISE_FAKE_INVALID_RATE        | 0                          | fake LLM: share of calls with invalid JSON |
    | LEARNWISE_FAKE_LATENCY             | 0                          | fake LLM: seconds added to every call      |
    | LEARNWISE_FAKE_SEED                | (random)                   | fake LLM: seed for reproducible faults     |
    | LEARNWISE_LOG_FORMAT               | json                       | `json` (one object per line) or `text`     |
    | LEARNWISE_LOG_LEVEL                | INFO                       | DEBUG, INFO, WARNING, ERROR                |
    | LEARNWISE_LOG_FILE                 | (stderr)                   | write logs to this file instead            |
    """

    database_path: str = DEFAULT_DATABASE_PATH
    llm_provider: LlmProviderName = "none"
    ollama_url: str = DEFAULT_OLLAMA_URL
    classifier_model: str = DEFAULT_CLASSIFIER_MODEL
    judge_model: str = DEFAULT_JUDGE_MODEL
    classifier_think: Think = False
    judge_think: Think = None
    llm_timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS
    fake_faults: FaultInjection = field(default_factory=FaultInjection)
    log_format: LogFormat = "json"
    log_level: str = "INFO"
    log_file: str | None = None
    process_retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    review: ReviewSettings = field(default_factory=ReviewSettings)

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "Settings":
        provider = env.get("LEARNWISE_LLM_PROVIDER", "none").strip().lower()
        if provider not in ("none", "ollama", "fake"):
            raise ValueError(
                f"LEARNWISE_LLM_PROVIDER must be 'none', 'ollama' or 'fake', not {provider!r}"
            )
        llm_timeout = float(env.get("LEARNWISE_LLM_TIMEOUT", DEFAULT_LLM_TIMEOUT_SECONDS))
        process_timeout = float(env.get("LEARNWISE_PROCESS_TIMEOUT", DEFAULT_PROCESS_TIMEOUT_SECONDS))
        return cls(
            database_path=env.get("LEARNWISE_DATABASE_PATH", DEFAULT_DATABASE_PATH),
            llm_provider=provider,  # type: ignore[arg-type]  # checked above
            ollama_url=env.get("LEARNWISE_OLLAMA_URL", DEFAULT_OLLAMA_URL),
            classifier_model=env.get("LEARNWISE_CLASSIFIER_MODEL", DEFAULT_CLASSIFIER_MODEL),
            judge_model=env.get("LEARNWISE_JUDGE_MODEL", DEFAULT_JUDGE_MODEL),
            classifier_think=parse_think(env.get("LEARNWISE_CLASSIFIER_THINK", "false")),
            judge_think=parse_think(env.get("LEARNWISE_JUDGE_THINK", "")),
            llm_timeout_seconds=llm_timeout,
            log_format=_log_format(env.get("LEARNWISE_LOG_FORMAT", "json")),
            log_level=env.get("LEARNWISE_LOG_LEVEL", "INFO").upper(),
            log_file=env.get("LEARNWISE_LOG_FILE") or None,
            fake_faults=FaultInjection(
                failure_rate=float(env.get("LEARNWISE_FAKE_FAILURE_RATE", 0)),
                invalid_output_rate=float(env.get("LEARNWISE_FAKE_INVALID_RATE", 0)),
                latency_seconds=float(env.get("LEARNWISE_FAKE_LATENCY", 0)),
                seed=int(env["LEARNWISE_FAKE_SEED"]) if env.get("LEARNWISE_FAKE_SEED") else None,
            ),
            process_retry_policy=RetryPolicy(total_timeout=process_timeout),
            # A review call may wait for a cold model load and a long "thinking" phase.
            review=ReviewSettings(
                retry_policy=RetryPolicy(max_attempts=3, total_timeout=2 * llm_timeout)
            ),
        )


def parse_think(value: str) -> Think:
    """Empty means the model's default; otherwise true/false or a level (low/medium/high)."""
    normalized = value.strip().lower()
    if normalized == "":
        return None
    if normalized in ("true", "1", "yes", "on"):
        return True
    if normalized in ("false", "0", "no", "off"):
        return False
    if normalized in ("low", "medium", "high"):
        return normalized
    raise ValueError(f"think must be true, false, low, medium or high, not {value!r}")


def _log_format(value: str) -> LogFormat:
    normalized = value.strip().lower()
    if normalized not in ("json", "text"):
        raise ValueError(f"LEARNWISE_LOG_FORMAT must be 'json' or 'text', not {value!r}")
    return normalized  # type: ignore[return-value]  # checked above
