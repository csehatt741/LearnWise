"""The fake LLM: deterministic classifier, judge and proposer, and fault injection."""

import json
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from learnwise.application.clients import (
    LLMClient,
    LlmInvalidOutputError,
    LlmPermanentError,
    LlmPurpose,
    LlmTransientError,
)
from learnwise.application.schemas import ClassificationOutput, JudgmentOutput, PromptProposalOutput
from learnwise.application.services.review_prompts import (
    JUDGE_SYSTEM_PROMPT,
    PROPOSER_SYSTEM_PROMPT,
    judge_user_prompt,
    proposer_user_prompt,
)
from learnwise.domain import (
    Category,
    Classification,
    PromptStatus,
    PromptVersion,
    Sample,
    Verdict,
)
from learnwise.infrastructure.llm import FakeLLMProvider, FaultInjection
from learnwise.infrastructure.llm.fake_provider import classify

BASE_PROMPT = "Classify football questions into match_result, player_information, team_information or other."


@pytest.mark.parametrize(
    ("message", "category"),
    [
        ("Who won the Champions League final in 2024?", "match_result"),
        ("How many goals did Haaland score last season?", "player_information"),
        ("Where does Arsenal play its home games?", "team_information"),
        ("What is the capital of France?", "other"),
    ],
)
def test_classifier_rules(message: str, category: str) -> None:
    assert classify(message, BASE_PROMPT) == category


def test_injuries_are_a_blind_spot_until_the_prompt_covers_them() -> None:
    question = "Is Mbappe's injury serious?"
    assert classify(question, BASE_PROMPT) == "other"
    assert classify(question, BASE_PROMPT + " Questions about injuries are player_information.") == (
        "player_information"
    )
    assert classify(question) == "player_information"  # the judge's view


async def test_classifier_role_through_llm_client() -> None:
    output = await LLMClient(FakeLLMProvider()).generate(
        system_prompt=BASE_PROMPT, user_prompt="Who won the final?", output_type=ClassificationOutput, purpose=LlmPurpose.CLASSIFY
    )
    assert output.category is Category.MATCH_RESULT


async def test_judge_role_spots_the_blind_spot() -> None:
    sample = Sample(
        id=uuid4(),
        input="Is Mbappe's injury serious?",
        output=Classification(Category.OTHER),  # what the blind classifier said
        prompt_version=PromptVersion(
            id=uuid4(),
            version=1,
            instructions=BASE_PROMPT,
            parent_version=None,
            reason="seed",
            review=None,
            status=PromptStatus.ACTIVE,
            created_at=datetime.now(UTC),
        ),
        created_at=datetime.now(UTC),
    )
    judgment = await LLMClient(FakeLLMProvider()).generate(
        system_prompt=JUDGE_SYSTEM_PROMPT,
        user_prompt=judge_user_prompt(sample),
        output_type=JudgmentOutput, purpose=LlmPurpose.JUDGE,
    )
    assert judgment.verdict is Verdict.INCORRECT
    assert judgment.expected_category is Category.PLAYER_INFORMATION


async def test_proposer_role_adds_guidance_for_the_mistakes() -> None:
    user_prompt = json.dumps(
        {
            "current_prompt": BASE_PROMPT,
            "mistakes": [
                {"message": "Is Saka injured?", "classified_as": "other",
                 "correct_category": "player_information", "judge_rationale": "x"}
            ],
        }
    )
    proposal = await LLMClient(FakeLLMProvider()).generate(
        system_prompt=PROPOSER_SYSTEM_PROMPT, user_prompt=user_prompt, output_type=PromptProposalOutput, purpose=LlmPurpose.PROPOSE
    )
    assert proposal.instructions.startswith(BASE_PROMPT)
    assert "Questions about injuries are player_information." in proposal.instructions
    assert classify("Is Saka injured?", proposal.instructions) == "player_information"


async def test_unknown_output_type_is_permanent() -> None:
    with pytest.raises(LlmPermanentError):
        await FakeLLMProvider().generate_structured(
            system_prompt="s", user_prompt="u", json_schema={"title": "Poem"}
        )


async def test_fault_injection_outage_and_invalid_output() -> None:
    outage = FakeLLMProvider(FaultInjection(failure_rate=1.0))
    with pytest.raises(LlmTransientError, match="simulated"):
        await LLMClient(outage).generate(system_prompt="s", user_prompt="u", output_type=ClassificationOutput, purpose=LlmPurpose.CLASSIFY)

    garbled = FakeLLMProvider(FaultInjection(invalid_output_rate=1.0))
    with pytest.raises(LlmInvalidOutputError):
        await LLMClient(garbled).generate(system_prompt="s", user_prompt="u", output_type=ClassificationOutput, purpose=LlmPurpose.CLASSIFY)


async def test_faults_are_reproducible_with_a_seed() -> None:
    async def outcomes(seed: int) -> list[str]:
        provider = FakeLLMProvider(FaultInjection(failure_rate=0.5, seed=seed))
        results = []
        for _ in range(20):
            try:
                await provider.generate_structured(
                    system_prompt="s", user_prompt="u", json_schema={"title": "ClassificationOutput"}
                )
                results.append("ok")
            except LlmTransientError:
                results.append("fail")
        return results

    first = await outcomes(7)
    assert first == await outcomes(7)
    assert "ok" in first and "fail" in first


async def test_latency_is_added_to_every_call() -> None:
    delays: list[float] = []

    async def record(seconds: float) -> None:
        delays.append(seconds)

    provider = FakeLLMProvider(FaultInjection(latency_seconds=1.5), sleep=record)
    await provider.generate_structured(
        system_prompt="s", user_prompt="u", json_schema={"title": "ClassificationOutput"}
    )
    assert delays == [1.5]


async def test_trigger_words_force_a_failure_on_every_attempt() -> None:
    provider = FakeLLMProvider()
    schema = {"title": "ClassificationOutput"}
    for _ in range(3):
        with pytest.raises(LlmTransientError, match="#outage"):
            await provider.generate_structured(system_prompt="s", user_prompt="Who won? #outage", json_schema=schema)
        reply = await provider.generate_structured(system_prompt="s", user_prompt="Who won? #invalid", json_schema=schema)
        assert reply.content == "Sorry, I cannot answer in JSON right now."
