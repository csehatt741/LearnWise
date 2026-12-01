from typing import Any

from learnwise.application.clients.llm import LlmPermanentError


class UnavailableLLMProvider:
    """Placeholder used when no LLM provider is configured.

    The service still starts (health checks, browsing stored data), and every
    LLM call fails fast with a clear, non-retryable error instead of hanging.
    """

    async def generate_structured(
        self, *, system_prompt: str, user_prompt: str, json_schema: dict[str, Any]
    ) -> str:
        raise LlmPermanentError("no LLM provider is configured")
