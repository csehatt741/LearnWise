from typing import Any, Protocol


class LLMProvider(Protocol):
    """Transport to an LLM provider, implemented by infrastructure.

    Adapters only move text: they do not validate the reply.
    """

    async def generate_structured(
        self, *, system_prompt: str, user_prompt: str, json_schema: dict[str, Any]
    ) -> str:
        """Return the model's raw JSON reply.

        Adapters should constrain the reply to `json_schema` where the provider
        supports it (structured outputs). Raises `LlmTransientError` or
        `LlmPermanentError` on transport failures.
        """
        ...
