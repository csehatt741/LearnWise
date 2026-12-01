"""`LLMProvider` for a local Ollama server, using the official `ollama` SDK
(native `/api/chat` endpoint).

The JSON schema is passed as `format`; Ollama turns it into a decoding
constraint, so the reply is schema-shaped JSON. `LLMClient` still validates it
with pydantic: a small local model can still get values wrong.
"""

from typing import Any

import httpx
import ollama
from ollama import AsyncClient

from learnwise.application.clients.llm import (
    LlmInvalidOutputError,
    LlmPermanentError,
    LlmReply,
    LlmTransientError,
)

DEFAULT_OLLAMA_URL = "http://localhost:11434"

Think = bool | str | None
"""Ollama's `think` option: False turns "thinking" off, True or a level
("low", "medium", "high") turns it on, None keeps the model's default."""


def create_ollama_client(
    host: str = DEFAULT_OLLAMA_URL, timeout: float = 120.0, **httpx_options: Any
) -> AsyncClient:
    """An Ollama client with a request timeout (the SDK's default is none).
    `httpx_options` go to the underlying `httpx.AsyncClient` (e.g. `transport`)."""
    return AsyncClient(host=host, timeout=timeout, **httpx_options)


class OllamaLLMProvider:
    """Sends one chat request per call and returns the raw JSON reply.

    Failures are translated: Ollama not running, a timeout or a 5xx/429 is
    `LlmTransientError`; a model that is not pulled or another 4xx is
    `LlmPermanentError`; an unusable reply is `LlmInvalidOutputError`.
    The SDK does not retry; the application's retry policy does.
    """

    def __init__(self, client: AsyncClient, model: str, think: Think = None) -> None:
        self._client = client
        self._model = model
        self._think = think

    @property
    def model(self) -> str:
        return self._model

    async def generate_structured(
        self, *, system_prompt: str, user_prompt: str, json_schema: dict[str, Any]
    ) -> LlmReply:
        try:
            response = await self._client.chat(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                format=json_schema,
                think=self._think,
            )
        except ConnectionError as exc:  # raised by the SDK when Ollama is not reachable
            raise LlmTransientError(f"Ollama unreachable: {exc}") from exc
        except httpx.TransportError as exc:  # timeouts, dropped connections
            raise LlmTransientError(f"Ollama request failed: {type(exc).__name__}: {exc}") from exc
        except ollama.ResponseError as exc:
            raise self._response_error(exc) from exc

        if response.done_reason == "length":
            raise LlmInvalidOutputError("reply was cut off (token limit reached)")
        if not response.message.content:
            raise LlmInvalidOutputError("reply has no content")
        return LlmReply(
            content=response.message.content,
            model=response.model or self._model,
            input_tokens=response.prompt_eval_count,
            output_tokens=response.eval_count,
        )

    def _response_error(self, exc: ollama.ResponseError) -> Exception:
        message = f"{exc.status_code}: {exc.error}"
        if exc.status_code == 404:
            return LlmPermanentError(f"{message} (run `ollama pull {self._model}`)")
        if exc.status_code in (408, 429) or exc.status_code >= 500 or exc.status_code == -1:
            # -1: the server reported an error without an HTTP status (e.g. mid-response)
            return LlmTransientError(message)
        return LlmPermanentError(message)
