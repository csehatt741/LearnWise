from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class LlmReply:
    """A provider's raw reply plus what it cost."""

    content: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class LLMProvider(Protocol):
    """Transport to an LLM provider, implemented by infrastructure.

    Adapters only move text: they do not validate the reply.
    """

    @property
    def model(self) -> str:
        """The model this provider calls (for logs and metrics)."""
        ...

    async def generate_structured(
        self, *, system_prompt: str, user_prompt: str, json_schema: dict[str, Any]
    ) -> LlmReply:
        """Return the model's raw JSON reply and its token usage.

        Adapters should constrain the reply to `json_schema` where the provider
        supports it (structured outputs). Raises `LlmTransientError` or
        `LlmPermanentError` on transport failures.
        """
        ...
