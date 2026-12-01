"""The HTTP API over the real app: SQLite, background review jobs, fake LLM providers."""

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from learnwise.app_host.container import LLMProviders
from learnwise.app_host.main import create_app
from learnwise.app_host.settings import Settings
from learnwise.application.clients import LLMProvider, LlmTransientError
from learnwise.application.retry import RetryPolicy
from learnwise.application.services import ReviewSettings
from tests.application.fakes import ScriptedProvider
from tests.application.test_review_service import EARLIER, NEW, ReviewProvider

NO_RETRY = RetryPolicy(max_attempts=1, base_delay=0, max_delay=0, total_timeout=5)
NO_WAIT = RetryPolicy(max_attempts=2, base_delay=0, max_delay=0, total_timeout=5)
MATCH_REPLY = '{"category": "match_result"}'


def client(tmp_path: Path, provider: LLMProvider | None = None) -> TestClient:
    settings = Settings(
        database_path=str(tmp_path / "learnwise.db"),
        process_retry_policy=NO_RETRY,
        review=ReviewSettings(retry_policy=NO_WAIT),
    )
    providers = LLMProviders(provider, provider) if provider else LLMProviders.unavailable()
    return TestClient(create_app(settings, providers))


@pytest.fixture
def scripted(tmp_path: Path) -> Iterator[tuple[TestClient, ScriptedProvider]]:
    provider = ScriptedProvider([MATCH_REPLY])
    with client(tmp_path, provider) as c:
        yield c, provider


def wait_until_finished(c: TestClient, location: str, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        body = c.get(location).json()
        if body["status"] in ("completed", "failed"):
            return body
        assert time.monotonic() < deadline, f"review still {body['status']} ({body['stage']})"
        time.sleep(0.01)


# --- POST /process ----------------------------------------------------------


def test_process_returns_a_validated_classification(scripted) -> None:
    c, provider = scripted
    response = c.post("/process", json={"message": "Who won the Champions League final in 2024?"})

    assert response.status_code == 200
    body = response.json()
    assert body["category"] == "match_result"
    assert body["prompt_version"] == 1
    UUID(body["sample_id"])
    assert len(provider.calls) == 1


def test_same_idempotency_key_returns_the_original_sample(scripted) -> None:
    c, provider = scripted
    request = {"json": {"message": "Who won?"}, "headers": {"Idempotency-Key": "req-1"}}
    first = c.post("/process", **request)
    retry = c.post("/process", **request)

    assert retry.status_code == 200
    assert retry.json() == first.json()
    assert len(provider.calls) == 1  # the retry did not call the LLM again


def test_idempotency_key_reused_for_another_message_conflicts(scripted) -> None:
    c, _ = scripted
    c.post("/process", json={"message": "Who won?"}, headers={"Idempotency-Key": "req-1"})
    response = c.post(
        "/process", json={"message": "Who is Pedri?"}, headers={"Idempotency-Key": "req-1"}
    )

    assert response.status_code == 409
    assert response.json()["code"] == "idempotency_conflict"


@pytest.mark.parametrize(
    ("body", "headers"),
    [
        ({"message": ""}, {}),
        ({"message": "x" * 2001}, {}),
        ({"message": "Who won?", "extra": 1}, {}),
        ({}, {}),
        ({"message": "Who won?"}, {"Idempotency-Key": "k" * 201}),
    ],
)
def test_invalid_requests_are_rejected_before_any_llm_call(scripted, body, headers) -> None:
    c, provider = scripted
    assert c.post("/process", json=body, headers=headers).status_code == 422
    assert provider.calls == []


def test_temporarily_unavailable_llm_returns_503_with_retry_after(tmp_path: Path) -> None:
    provider = ScriptedProvider([LlmTransientError("429 rate limited", retry_after=2.5)])
    with client(tmp_path, provider) as c:
        response = c.post("/process", json={"message": "Who won?"})

    assert response.status_code == 503
    assert response.json()["code"] == "llm_unavailable"
    assert response.headers["Retry-After"] == "3"


def test_unusable_llm_output_returns_502(tmp_path: Path) -> None:
    with client(tmp_path, ScriptedProvider(['{"category": "weather"}'])) as c:
        response = c.post("/process", json={"message": "Who won?"})

    assert response.status_code == 502
    assert response.json()["code"] == "llm_invalid_output"


def test_without_a_configured_provider_processing_returns_502(tmp_path: Path) -> None:
    with client(tmp_path) as c:
        response = c.post("/process", json={"message": "Who won?"})

    assert response.status_code == 502
    assert response.json()["code"] == "llm_rejected"


# --- POST /reviews and GET /reviews/{review_id} ----------------------------


def test_improvement_loop_over_http(tmp_path: Path) -> None:
    with client(tmp_path, ReviewProvider()) as c:
        # Round 1: the first review only labels samples.
        for message in EARLIER:
            assert c.post("/process", json={"message": message}).status_code == 200
        accepted = c.post("/reviews")
        assert accepted.status_code == 202
        assert accepted.json()["status"] == "queued"
        location = accepted.headers["Location"]
        assert location.endswith(f"/reviews/{accepted.json()['review_id']}")

        first = wait_until_finished(c, location)
        assert first["status"] == "completed"
        assert "not enough earlier" in first["reason"]
        assert len(first["items"]) == len(EARLIER)
        assert all(item["verdict"] for item in first["items"])

        # Round 2: errors in new samples lead to a better, promoted prompt.
        for message in NEW:
            c.post("/process", json={"message": message})
        second = wait_until_finished(c, c.post("/reviews").headers["Location"])
        assert second["promoted"] is True
        assert (second["baseline_version"], second["candidate_version"]) == (1, 2)
        assert second["candidate_score"] >= second["baseline_score"]
        assert sorted(second["evaluation_sample_ids"]) == sorted(
            item["sample_id"] for item in first["items"]
        )
        assert [i["verdict"] for i in second["items"]].count("incorrect") == 1

        # New requests use the promoted prompt.
        after = c.post("/process", json={"message": "team: who coaches Ajax?"})
        assert after.json()["prompt_version"] == 2


def test_unknown_review_is_404(scripted) -> None:
    c, _ = scripted
    response = c.get(f"/reviews/{uuid4()}")
    assert response.status_code == 404
    assert response.json()["code"] == "review_not_found"


def test_malformed_review_id_is_422(scripted) -> None:
    c, _ = scripted
    assert c.get("/reviews/not-a-uuid").status_code == 422
