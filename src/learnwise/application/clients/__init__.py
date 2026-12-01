"""Interfaces for external clients (LLM providers, job scheduler) implemented
outside the application."""

from learnwise.application.clients.job_scheduler import JobScheduler
from learnwise.application.clients.llm import (
    LLMClient,
    LlmCall,
    LlmCallLog,
    LlmError,
    LlmInvalidOutputError,
    LlmOutcome,
    LlmPermanentError,
    LLMProvider,
    LlmPurpose,
    LlmReply,
    LlmTransientError,
    NullLlmCallLog,
)

__all__ = [
    "JobScheduler",
    "LLMClient",
    "LLMProvider",
    "LlmCall",
    "LlmCallLog",
    "LlmError",
    "LlmInvalidOutputError",
    "LlmOutcome",
    "LlmPermanentError",
    "LlmPurpose",
    "LlmReply",
    "LlmTransientError",
    "NullLlmCallLog",
]
