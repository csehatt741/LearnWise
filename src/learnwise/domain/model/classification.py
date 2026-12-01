from dataclasses import dataclass
from enum import StrEnum


class Category(StrEnum):
    """What a football-related message is asking about."""

    MATCH_RESULT = "match_result"
    PLAYER_INFORMATION = "player_information"
    TEAM_INFORMATION = "team_information"
    OTHER = "other"


@dataclass(frozen=True, slots=True)
class Classification:
    """Structured output of the football match information classifier.

    Example: "Who won the Champions League final in 2024?" -> MATCH_RESULT
    """

    category: Category
