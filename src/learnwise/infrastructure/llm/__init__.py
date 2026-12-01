"""LLM provider adapters implementing `learnwise.application.clients.LLMProvider`."""

from learnwise.infrastructure.llm.fake_provider import FakeLLMProvider, FaultInjection
from learnwise.infrastructure.llm.ollama_provider import (
    DEFAULT_OLLAMA_URL,
    OllamaLLMProvider,
    Think,
    create_ollama_client,
)
from learnwise.infrastructure.llm.unavailable import UnavailableLLMProvider

__all__ = [
    "DEFAULT_OLLAMA_URL",
    "FakeLLMProvider",
    "FaultInjection",
    "OllamaLLMProvider",
    "Think",
    "UnavailableLLMProvider",
    "create_ollama_client",
]
