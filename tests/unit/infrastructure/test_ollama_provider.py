"""OllamaProvider against a fake Ollama server (httpx MockTransport): the
request it sends, and how every kind of reply or failure is translated."""

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from learnwise.application.clients import (
    LLMClient,
    LlmInvalidOutputError,
    LlmPermanentError,
    LlmPurpose,
    LlmReply,
    LlmTransientError,
)
from learnwise.application.schemas import ClassificationOutput
from learnwise.domain import Category
from learnwise.infrastructure.llm import OllamaLLMProvider, Think, create_ollama_client

Handler = Callable[[httpx.Request], httpx.Response]


def chat_response(
    content: str = '{"category": "match_result"}', done_reason: str = "stop"
) -> dict[str, Any]:
    return {
        "model": "qwen3:1.7b",
        "created_at": "2026-12-01T12:00:00Z",
        "message": {"role": "assistant", "content": content, "thinking": "hmm"},
        "done": True,
        "done_reason": done_reason,
        "prompt_eval_count": 42,
        "eval_count": 7,
    }


class FakeOllama:
    """Records requests and answers with the handler's response."""

    def __init__(self, handler: Handler) -> None:
        self.requests: list[httpx.Request] = []
        self._handler = handler

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._handler(request)

    def body(self, index: int = 0) -> dict[str, Any]:
        return json.loads(self.requests[index].content)

    def provider(self, model: str = "qwen3:1.7b", think: Think = None) -> OllamaLLMProvider:
        client = create_ollama_client(
            "http://ollama.test:11434", timeout=5, transport=httpx.MockTransport(self)
        )
        return OllamaLLMProvider(client, model, think)


def reply(status: int, body: dict[str, Any]) -> Handler:
    return lambda request: httpx.Response(status, json=body)


async def generate(provider: OllamaLLMProvider) -> LlmReply:
    return await provider.generate_structured(
        system_prompt="Classify football questions.",
        user_prompt="Who won the 2024 final?",
        json_schema=ClassificationOutput.model_json_schema(),
    )


async def test_sends_prompts_and_schema_to_the_chat_endpoint() -> None:
    server = FakeOllama(reply(200, chat_response()))
    reply_ = await generate(server.provider("qwen3:1.7b"))
    assert reply_ == LlmReply(
        content='{"category": "match_result"}', model="qwen3:1.7b", input_tokens=42, output_tokens=7
    )

    [request] = server.requests
    assert (request.method, str(request.url)) == ("POST", "http://ollama.test:11434/api/chat")
    body = server.body()
    assert body["model"] == "qwen3:1.7b"
    assert body["stream"] is False
    assert body["messages"] == [
        {"role": "system", "content": "Classify football questions."},
        {"role": "user", "content": "Who won the 2024 final?"},
    ]
    assert body["format"] == ClassificationOutput.model_json_schema()
    assert body.get("think") is None  # model default


@pytest.mark.parametrize("think", [False, True, "low"])
async def test_think_option_is_sent_when_configured(think: Think) -> None:
    server = FakeOllama(reply(200, chat_response()))
    await generate(server.provider(think=think))
    assert server.body()["think"] == think


async def test_works_end_to_end_with_llm_client_validation() -> None:
    server = FakeOllama(reply(200, chat_response('{\n\n"category": "team_information" }')))
    output = await LLMClient(server.provider()).generate(
        system_prompt="s", user_prompt="u", output_type=ClassificationOutput, purpose=LlmPurpose.CLASSIFY
    )
    assert output.category is Category.TEAM_INFORMATION


async def test_ollama_not_running_is_transient() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(LlmTransientError, match="unreachable"):
        await generate(FakeOllama(refuse).provider())


@pytest.mark.parametrize(
    "error", [httpx.ReadTimeout("slow model"), httpx.RemoteProtocolError("dropped")]
)
async def test_timeouts_and_dropped_connections_are_transient(error: Exception) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise error

    with pytest.raises(LlmTransientError, match=type(error).__name__):
        await generate(FakeOllama(fail).provider())


async def test_model_not_pulled_is_permanent_with_a_hint() -> None:
    server = FakeOllama(reply(404, {"error": "model 'big:70b' not found"}))
    with pytest.raises(LlmPermanentError, match="ollama pull big:70b"):
        await generate(server.provider("big:70b"))


@pytest.mark.parametrize("status", [408, 429, 500, 503])
async def test_retryable_statuses_are_transient(status: int) -> None:
    server = FakeOllama(reply(status, {"error": "busy"}))
    with pytest.raises(LlmTransientError):
        await generate(server.provider())
    assert len(server.requests) == 1  # no retries inside the SDK


@pytest.mark.parametrize("status", [400, 401, 422])
async def test_other_client_errors_are_permanent(status: int) -> None:
    server = FakeOllama(reply(status, {"error": "bad request"}))
    with pytest.raises(LlmPermanentError):
        await generate(server.provider())


async def test_truncated_reply_is_invalid_output() -> None:
    server = FakeOllama(reply(200, chat_response('{"categ', done_reason="length")))
    with pytest.raises(LlmInvalidOutputError, match="cut off"):
        await generate(server.provider())


async def test_empty_reply_is_invalid_output() -> None:
    server = FakeOllama(reply(200, chat_response(content="")))
    with pytest.raises(LlmInvalidOutputError):
        await generate(server.provider())


async def test_client_points_at_the_configured_host_with_a_timeout() -> None:
    client = create_ollama_client("http://gpu-box:11434", timeout=42)
    http = client._client
    assert str(http.base_url) == "http://gpu-box:11434"
    assert http.timeout.read == 42
    await client.close()
