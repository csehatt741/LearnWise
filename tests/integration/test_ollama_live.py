"""Against a real local Ollama. Opt-in (slow: a cold model load takes ~40 s):

    LEARNWISE_TEST_OLLAMA=1 uv run pytest tests/integration/test_ollama_live.py

LEARNWISE_OLLAMA_URL and LEARNWISE_CLASSIFIER_MODEL pick the server and model.
"""

import os

import pytest

from learnwise.app_host.bootstrap import INITIAL_INSTRUCTIONS
from learnwise.application.clients import LLMClient, LlmPurpose
from learnwise.application.schemas import ClassificationOutput
from learnwise.domain import Category
from learnwise.infrastructure.llm import DEFAULT_OLLAMA_URL, OllamaLLMProvider, create_ollama_client

pytestmark = pytest.mark.skipif(
    os.environ.get("LEARNWISE_TEST_OLLAMA") != "1", reason="set LEARNWISE_TEST_OLLAMA=1"
)


async def test_classifies_with_a_real_local_model() -> None:
    client = create_ollama_client(os.environ.get("LEARNWISE_OLLAMA_URL", DEFAULT_OLLAMA_URL))
    model = os.environ.get("LEARNWISE_CLASSIFIER_MODEL", "qwen3:1.7b")
    try:
        output = await LLMClient(OllamaLLMProvider(client, model, think=False)).generate(
            system_prompt=INITIAL_INSTRUCTIONS,
            user_prompt="Who won the Champions League final in 2024?",
            output_type=ClassificationOutput, purpose=LlmPurpose.CLASSIFY,
        )
    finally:
        await client.close()
    assert output.category is Category.MATCH_RESULT
