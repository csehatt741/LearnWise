from uuid import uuid4

import pytest

from learnwise.domain import Category, Classification, PromptEvaluationService

MATCH = Classification(Category.MATCH_RESULT)
PLAYER = Classification(Category.PLAYER_INFORMATION)
OTHER = Classification(Category.OTHER)


@pytest.fixture
def service() -> PromptEvaluationService:
    return PromptEvaluationService()


def test_accuracy_counts_exact_matches(service: PromptEvaluationService) -> None:
    a, b, c, d = uuid4(), uuid4(), uuid4(), uuid4()
    expected = {a: MATCH, b: MATCH, c: OTHER, d: OTHER}
    predictions = {
        a: MATCH,   # match
        b: PLAYER,  # wrong category
        c: OTHER,   # match
        # d missing -> counts as wrong
    }
    assert service.accuracy(predictions, expected) == 0.5


def test_accuracy_requires_expected_samples(service: PromptEvaluationService) -> None:
    with pytest.raises(ValueError):
        service.accuracy({}, {})


@pytest.mark.parametrize(
    ("baseline", "candidate", "promote"),
    [(0.8, 0.9, True), (0.8, 0.8, True), (0.8, 0.79, False)],
)
def test_should_promote_only_if_not_worse(
    service: PromptEvaluationService, baseline: float, candidate: float, promote: bool
) -> None:
    assert service.should_promote(baseline, candidate) is promote
