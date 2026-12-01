"""A deterministic stand-in for a real LLM, so the service can be run, demonstrated
and tested without one (`LEARNWISE_LLM_PROVIDER=fake`).

It plays all three roles, recognised by the output schema it is asked for:

- classifier (`ClassificationOutput`): keyword rules. It has a deliberate blind
  spot: questions about injuries are only recognised as `player_information`
  once the prompt mentions injuries. Until then they come out as `other`.
- judge (`JudgmentOutput`): knows every rule, so it spots the blind spot.
- proposer (`PromptProposalOutput`): appends guidance for the mistakes it is
  shown, e.g. "Questions about injuries are player_information."

So the improvement loop is observable end to end: misclassify, judge finds the
error, a better prompt is proposed, promoted, and the next request is right.

Fault injection makes failure handling demonstrable too: a share of calls can
fail as a transient outage or return invalid JSON, and every call can be slowed.
A seed makes all of it reproducible. For a specific request, a trigger word in
the message forces a failure on every attempt: `#outage` (provider down) or
`#invalid` (unusable output). Such requests fail, so they never become samples.
"""

import asyncio
import json
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from learnwise.application.clients.llm import LlmPermanentError, LlmReply, LlmTransientError


OUTAGE_TRIGGER = "#outage"
INVALID_TRIGGER = "#invalid"


@dataclass(frozen=True, slots=True)
class _Rule:
    keywords: tuple[str, ...]
    category: str
    topic: str
    needs_guidance: bool = False
    """Blind spot: the classifier only applies the rule when its prompt mentions `topic`."""


_RULES = (
    _Rule(("injur",), "player_information", "injuries", needs_guidance=True),
    _Rule(("goals", "how old", "born", "transfer", "contract", "player"), "player_information", "players"),
    _Rule(("stadium", "club", "squad", "coach", "manager", "home games", "founded"), "team_information", "teams"),
    _Rule(("won", "win", "score", "final", "beat", "result", "draw", "lost"), "match_result", "matches"),
)


def classify(message: str, instructions: str | None = None) -> str:
    """The fake classifier. With `instructions=None` every rule applies (the judge's view)."""
    text = message.lower()
    guidance = instructions.lower() if instructions is not None else None
    for rule in _RULES:
        if any(keyword in text for keyword in rule.keywords):
            if rule.needs_guidance and guidance is not None and rule.topic not in guidance:
                continue  # blind spot: not covered by the prompt yet
            return rule.category
    return "other"


@dataclass(frozen=True, slots=True)
class FaultInjection:
    failure_rate: float = 0.0
    """Share of calls that fail like a provider outage (`LlmTransientError`)."""
    invalid_output_rate: float = 0.0
    """Share of calls that return a reply that is not valid JSON."""
    latency_seconds: float = 0.0
    """Delay added to every call."""
    seed: int | None = None


class FakeLLMProvider:
    model = "fake"

    def __init__(
        self,
        faults: FaultInjection = FaultInjection(),
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._faults = faults
        self._random = random.Random(faults.seed)
        self._sleep = sleep

    async def generate_structured(
        self, *, system_prompt: str, user_prompt: str, json_schema: dict[str, Any]
    ) -> LlmReply:
        content = await self._content(system_prompt, user_prompt, json_schema)
        return LlmReply(
            content=content,
            model=self.model,
            # Rough token counts (about 4 characters per token), so usage stats have data.
            input_tokens=(len(system_prompt) + len(user_prompt)) // 4 + 1,
            output_tokens=len(content) // 4 + 1,
        )

    async def _content(
        self, system_prompt: str, user_prompt: str, json_schema: dict[str, Any]
    ) -> str:
        if self._faults.latency_seconds:
            await self._sleep(self._faults.latency_seconds)
        if OUTAGE_TRIGGER in user_prompt:
            raise LlmTransientError("simulated provider outage (fake LLM, #outage)")
        if INVALID_TRIGGER in user_prompt:
            return "Sorry, I cannot answer in JSON right now."
        roll = self._random.random()
        if roll < self._faults.failure_rate:
            raise LlmTransientError("simulated provider outage (fake LLM)")
        if roll < self._faults.failure_rate + self._faults.invalid_output_rate:
            return "Sorry, I cannot answer in JSON right now."

        role = json_schema.get("title")
        if role == "ClassificationOutput":
            return json.dumps({"category": classify(user_prompt, system_prompt)})
        if role == "JudgmentOutput":
            return _judge(user_prompt)
        if role == "PromptProposalOutput":
            return _propose(user_prompt)
        raise LlmPermanentError(f"fake LLM cannot produce {role!r}")


def _judge(user_prompt: str) -> str:
    sample = json.loads(user_prompt)  # {"message", "classification"} from the judge prompt
    expected = classify(sample["message"])
    correct = sample["classification"] == expected
    return json.dumps(
        {
            "verdict": "correct" if correct else "incorrect",
            "expected_category": expected,
            "rationale": "matches the rules" if correct else f"this question is {expected}",
        }
    )


def _propose(user_prompt: str) -> str:
    request = json.loads(user_prompt)  # {"current_prompt", "mistakes": [...]} from the proposer prompt
    instructions: str = request["current_prompt"]
    additions = []
    for mistake in request["mistakes"]:
        text = mistake["message"].lower()
        for rule in _RULES:
            if (
                rule.needs_guidance
                and rule.topic not in instructions.lower()
                and any(keyword in text for keyword in rule.keywords)
            ):
                line = f"Questions about {rule.topic} are {rule.category}."
                if line not in additions:
                    additions.append(line)
    if not additions:
        additions = ["Read each question carefully before choosing a category."]
    return json.dumps(
        {
            "instructions": instructions.rstrip() + "\n" + "\n".join(additions),
            "reason": "Added guidance for misclassified questions: " + " ".join(additions),
        }
    )
