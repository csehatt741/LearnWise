import pytest

from learnwise.application.clients import (
    LLMClient,
    LlmInvalidOutputError,
    LlmPermanentError,
    LlmPurpose,
    LlmTransientError,
)
from learnwise.application.schemas import ClassificationOutput
from learnwise.domain import Category, Classification
from tests.application.fakes import ScriptedProvider


async def generate(reply: str | Exception) -> ClassificationOutput:
    client = LLMClient(ScriptedProvider([reply]))
    return await client.generate(
        system_prompt="sys", user_prompt="question", output_type=ClassificationOutput, purpose=LlmPurpose.CLASSIFY
    )


async def test_valid_reply_is_parsed_into_the_output_type() -> None:
    output = await generate('{"category": "match_result"}')
    assert output == ClassificationOutput(category=Category.MATCH_RESULT)
    assert output.to_domain() == Classification(Category.MATCH_RESULT)


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param("The answer is match_result.", id="not-json"),
        pytest.param('{"category": "weather"}', id="unknown-category"),
        pytest.param('{"category": "other", "confidence": 0.9}', id="extra-field"),
        pytest.param("{}", id="missing-field"),
        pytest.param('["match_result"]', id="wrong-shape"),
    ],
)
async def test_invalid_reply_raises_invalid_output(reply: str) -> None:
    with pytest.raises(LlmInvalidOutputError) as info:
        await generate(reply)
    assert "ClassificationOutput" in str(info.value)
    assert reply not in str(info.value)  # the raw reply is not leaked into the error


async def test_sends_prompt_and_schema_to_provider() -> None:
    provider = ScriptedProvider(['{"category": "other"}'])
    await LLMClient(provider).generate(
        system_prompt="instructions",
        user_prompt="Where does Arsenal play?",
        output_type=ClassificationOutput, purpose=LlmPurpose.CLASSIFY,
    )

    [call] = provider.calls
    assert call.system_prompt == "instructions"
    assert call.user_prompt == "Where does Arsenal play?"
    assert call.json_schema == ClassificationOutput.model_json_schema()
    category_enum = call.json_schema["$defs"]["Category"]["enum"]
    assert category_enum == [c.value for c in Category]


@pytest.mark.parametrize("error", [LlmTransientError("503"), LlmPermanentError("400")])
async def test_provider_errors_pass_through(error: Exception) -> None:
    with pytest.raises(type(error)) as info:
        await generate(error)
    assert info.value is error
