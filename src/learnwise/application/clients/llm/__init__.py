"""LLM access: the provider interface (implemented by infrastructure), the
validating client, and the errors both use."""

from learnwise.application.clients.llm.errors import (
    LlmError,
    LlmInvalidOutputError,
    LlmPermanentError,
    LlmTransientError,
)
from learnwise.application.clients.llm.llm_client import LLMClient
from learnwise.application.clients.llm.llm_provider import LLMProvider

__all__ = [
    "LLMClient",
    "LLMProvider",
    "LlmError",
    "LlmInvalidOutputError",
    "LlmPermanentError",
    "LlmTransientError",
]
