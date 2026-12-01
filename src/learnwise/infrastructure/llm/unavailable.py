from typing import Any

from learnwise.application.clients.llm import LlmPermanentError, LlmReply


class UnavailableLLMProvider:
    """Placeholder used when no LLM provider is configured.

    The service still starts (health checks, browsing stored data), and every
    LLM call fails fast with a clear, non-retryable error instead of hanging.
    """

    model = "none"

    async def generate_structured(
        self, *, system_prompt: str, user_prompt: str, json_schema: dict[str, Any]
    ) -> LlmReply:
        raise LlmPermanentError("no LLM provider is configured")
