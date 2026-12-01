import os
from collections.abc import Mapping
from dataclasses import dataclass, field

from learnwise.application.retry import RetryPolicy
from learnwise.application.services import ReviewSettings


DEFAULT_DATABASE_PATH = "learnwise.db"


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime configuration. Only the database path comes from the
    environment for now; the rest keeps the application defaults."""

    database_path: str = DEFAULT_DATABASE_PATH
    process_retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    review: ReviewSettings = field(default_factory=ReviewSettings)

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "Settings":
        return cls(database_path=env.get("LEARNWISE_DATABASE_PATH", DEFAULT_DATABASE_PATH))
