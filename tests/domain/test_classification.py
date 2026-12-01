import dataclasses

import pytest

from learnwise.domain import Category, Classification


def test_category_values_are_stable_strings() -> None:
    assert [c.value for c in Category] == [
        "match_result", "player_information", "team_information", "other",
    ]


def test_classification_has_value_equality() -> None:
    a = Classification(Category.MATCH_RESULT)
    assert a == Classification(Category("match_result"))
    assert a != Classification(Category.OTHER)


def test_classification_is_immutable() -> None:
    c = Classification(Category.MATCH_RESULT)
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.category = Category.OTHER  # type: ignore[misc]
