from datetime import UTC, datetime
from uuid import uuid4

from learnwise.domain import PromptRepository, PromptStatus, PromptVersion

INITIAL_INSTRUCTIONS = """\
You classify football questions into exactly one category:
- match_result: outcomes or scores of specific matches, finals or tournaments
  (e.g. "Who won the Champions League final in 2024?")
- player_information: facts about an individual player (stats, transfers, career, nationality)
- team_information: facts about a club or national team (squad, stadium, history, manager)
- other: anything else, including questions that are not about football"""


async def ensure_active_prompt(prompts: PromptRepository) -> PromptVersion:
    """Seed the first prompt version on a fresh database; later starts keep
    whatever is active (possibly a version promoted by a review)."""
    active = await prompts.get_active()
    if active is not None:
        return active
    initial = PromptVersion(
        id=uuid4(),
        version=await prompts.next_version(),
        instructions=INITIAL_INSTRUCTIONS,
        parent_version=None,
        reason="initial prompt",
        review=None,
        status=PromptStatus.ACTIVE,
        created_at=datetime.now(UTC),
    )
    await prompts.add(initial)
    return initial
