"""Observability over the real app (SQLite, background jobs, fake LLM): the LLM
call log, /metrics, /stats, the review trace, and correlated logs."""

import json
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from learnwise.app_host.demo import FIRST_BATCH, INJURY_QUESTION, SECOND_BATCH
from learnwise.app_host.logging_config import JsonFormatter
from learnwise.app_host.main import create_app
from learnwise.app_host.settings import Settings
from learnwise.application.clients import LlmCall, LlmOutcome, LlmPurpose
from learnwise.application.retry import RetryPolicy
from learnwise.infrastructure.sqlite import Database, SqliteLlmCallLog


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    settings = Settings(
        database_path=str(tmp_path / "learnwise.db"),
        llm_provider="fake",
        process_retry_policy=RetryPolicy(base_delay=0, max_delay=0),
    )
    with TestClient(create_app(settings)) as c:
        yield c


def wait_until_finished(c: TestClient, location: str) -> dict[str, Any]:
    deadline = time.monotonic() + 10
    while (review := c.get(location).json())["status"] not in ("completed", "failed"):
        assert time.monotonic() < deadline
        time.sleep(0.01)
    return review


def run_improvement_loop(c: TestClient) -> str:
    """Two reviews with the fake LLM; returns the id of the promoting review."""
    for message in FIRST_BATCH:
        c.post("/process", json={"message": message})
    wait_until_finished(c, c.post("/reviews").headers["Location"])
    for message in SECOND_BATCH:
        c.post("/process", json={"message": message})
    second = wait_until_finished(c, c.post("/reviews").headers["Location"])
    assert second["promoted"] is True
    return second["review_id"]


# --- SQLite call log --------------------------------------------------------


async def test_llm_call_log_round_trip(tmp_path: Path) -> None:
    db = Database(tmp_path / "calls.db")
    await db.connect()
    try:
        log = SqliteLlmCallLog(db)
        review_id = uuid4()
        old = datetime.now(UTC) - timedelta(hours=2)
        calls = [
            LlmCall(uuid4(), old, LlmPurpose.CLASSIFY, "m", LlmOutcome.OK, 12.5, 30, 5, request_id="r1"),
            LlmCall(uuid4(), datetime.now(UTC), LlmPurpose.JUDGE, "m", LlmOutcome.TRANSIENT_ERROR, 99.0,
                    error="busy", review_id=str(review_id), stage="judge"),
        ]
        for c in calls:
            await log.record(c)

        assert await log.for_request("r1") == [calls[0]]
        assert await log.for_review(review_id) == [calls[1]]
        assert await log.since(datetime.now(UTC) - timedelta(hours=1)) == [calls[1]]
    finally:
        await db.close()


# --- a single request -------------------------------------------------------


def test_a_request_can_be_traced_by_its_request_id(client: TestClient, caplog) -> None:
    caplog.set_level("INFO", logger="learnwise")
    response = client.post(
        "/process", json={"message": "Who won the final?"}, headers={"X-Request-ID": "trace-me-1"}
    )
    assert response.headers["X-Request-ID"] == "trace-me-1"

    traced = [
        r for r in caplog.records if getattr(r, "context", {}).get("request_id") == "trace-me-1"
    ]
    assert [r.event for r in traced] == ["llm.call", "process.classified", "http.request"]
    classified = traced[1].fields
    assert classified["sample_id"] == response.json()["sample_id"]
    assert classified["category"] == response.json()["category"]


def test_logs_never_contain_the_message_text(client: TestClient, caplog) -> None:
    caplog.set_level("DEBUG", logger="learnwise")
    secret = "Is Mbappe's injury serious? my-secret-marker"
    client.post("/process", json={"message": secret})
    run_improvement_loop(client)
    assert "my-secret-marker" not in caplog.text
    for record in caplog.records:
        assert "my-secret-marker" not in str(getattr(record, "fields", ""))


# --- a single review --------------------------------------------------------


def test_review_trace_shows_samples_prompt_change_and_decision(client: TestClient) -> None:
    review_id = run_improvement_loop(client)
    trace = client.get(f"/reviews/{review_id}/trace").json()

    assert trace["status"] == "completed"
    assert {s["input"] for s in trace["samples_reviewed"]} >= set(SECOND_BATCH)
    injury = next(s for s in trace["samples_reviewed"] if "injury" in s["input"])
    assert (injury["output"], injury["verdict"], injury["expected"]) == (
        "other", "incorrect", "player_information",
    )

    change = trace["prompt_change"]
    assert (change["baseline_version"], change["candidate_version"]) == (1, 2)
    assert change["candidate_status"] == "active"
    assert "+Questions about injuries are player_information." in change["diff"]
    assert change["reason"]

    assert trace["evaluation"]["candidate_score"] > trace["evaluation"]["baseline_score"]
    assert trace["decision"] == {
        "outcome": "promoted",
        "promoted": True,
        "reason": trace["decision"]["reason"],
        "error": None,
    }
    purposes = {call["purpose"] for call in trace["llm_calls"]}
    assert purposes == {"judge", "propose", "evaluate"}
    assert {call["stage"] for call in trace["llm_calls"]} == {"judge", "propose", "evaluate"}


def test_unknown_review_trace_is_404(client: TestClient) -> None:
    assert client.get(f"/reviews/{uuid4()}/trace").status_code == 404


def test_review_events_carry_the_review_id(client: TestClient, caplog) -> None:
    caplog.set_level("INFO", logger="learnwise")
    review_id = run_improvement_loop(client)
    formatted = [json.loads(JsonFormatter().format(r)) for r in caplog.records]
    review_lines = [f for f in formatted if f.get("review_id") == review_id]
    assert {
        "review.started",
        "review.judged",
        "review.candidate_proposed",
        "review.evaluated",
        "review.decided",
    } <= {f["event"] for f in review_lines}
    assert all(f.get("stage") for f in review_lines if f["event"] != "review.requested")
    # The request that asked for the review is linked to it.
    requested = [f for f in formatted if f["event"] == "review.requested" and f["review_id"] == review_id]
    assert requested and requested[0]["request_id"]


# --- overall ------------------------------------------------------------------


def test_metrics_cover_http_llm_and_reviews(client: TestClient) -> None:
    run_improvement_loop(client)
    text = client.get("/metrics").text
    assert 'learnwise_http_requests_total{method="POST",route="/process",status="200"}' in text
    assert 'learnwise_llm_calls_total{model="fake",outcome="ok",purpose="classify"}' in text
    assert 'learnwise_llm_call_duration_seconds_count{model="fake",purpose="judge"}' in text
    assert 'learnwise_llm_tokens_total{direction="input",model="fake",purpose="evaluate"}' in text
    assert 'learnwise_reviews_finished_total{outcome="promoted"} 1.0' in text
    assert 'learnwise_reviews_finished_total{outcome="not_enough_labels"} 1.0' in text


def test_stats_summarise_llm_usage(client: TestClient) -> None:
    run_improvement_loop(client)
    client.post("/process", json={"message": INJURY_QUESTION})
    stats = client.get("/stats", params={"window_minutes": 5}).json()

    assert stats["active_prompt_version"] == 2
    usage = {(row["purpose"], row["model"]): row for row in stats["llm"]}
    assert set(usage) == {("classify", "fake"), ("judge", "fake"), ("propose", "fake"), ("evaluate", "fake")}
    classify = usage[("classify", "fake")]
    assert classify["calls"] == len(FIRST_BATCH) + len(SECOND_BATCH) + 1
    assert classify["error_rate"] == 0.0
    assert classify["input_tokens"] > 0
    assert client.get("/stats", params={"window_minutes": 0}).status_code == 422
