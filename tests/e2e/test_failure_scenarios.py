"""End-to-end proof of the failure scenarios the service is designed for.

Each test drives the real app over HTTP (SQLite file, background review jobs,
error mapping, logging, metrics) and replaces only the LLM. The checks cover
what the caller sees AND what the system did: rows stored, LLM calls recorded,
prompt statuses, review state.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from learnwise.app_host.demo import FIRST_BATCH, SECOND_BATCH
from learnwise.application.clients import (
    LlmPermanentError,
    LlmTransientError,
)
from learnwise.infrastructure.llm import OllamaLLMProvider, create_ollama_client
from tests.e2e.conftest import (
    CLASSIFY,
    HANG,
    INVALID,
    JUDGE,
    ControlledLLM,
    Crash,
    E2E,
)

QUESTION = "Who won the Champions League final in 2024?"


def samples(app: E2E) -> int:
    return app.rows("SELECT COUNT(*) FROM samples")[0][0]


def llm_outcomes(app: E2E, request_id: str) -> list[str]:
    return [r[0] for r in app.rows("SELECT outcome FROM llm_calls WHERE request_id = ? ORDER BY at", request_id)]


# === Callers retry over unreliable networks ===================================


def test_retried_request_returns_the_original_sample_without_a_new_llm_call(app: E2E, llm: ControlledLLM) -> None:
    first = app.process(QUESTION, key="order-1")
    retry = app.process(QUESTION, key="order-1")

    assert first.status_code == retry.status_code == 200
    assert retry.json() == first.json()
    assert llm.calls[CLASSIFY] == 1
    assert samples(app) == 1


def test_reusing_a_key_for_another_message_is_a_conflict(app: E2E) -> None:
    app.process(QUESTION, key="order-1")
    response = app.process("Where does Arsenal play?", key="order-1")

    assert response.status_code == 409
    assert response.json()["code"] == "idempotency_conflict"
    assert samples(app) == 1


def test_concurrent_duplicates_store_one_sample(tmp_path: Path) -> None:
    slow = ControlledLLM(latency_seconds=0.3)  # both requests are in flight at once
    app = E2E(tmp_path / "learnwise.db", slow).start()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(lambda _: app.process(QUESTION, key="dup-1"), range(2)))

        assert [r.status_code for r in responses] == [200, 200]
        assert responses[0].json()["sample_id"] == responses[1].json()["sample_id"]
        assert app.rows("SELECT COUNT(*) FROM samples WHERE idempotency_key = 'dup-1'")[0][0] == 1
    finally:
        app.stop()


# === The LLM provider is unreliable ============================================


def test_transient_llm_failure_is_retried_transparently(app: E2E, llm: ControlledLLM) -> None:
    llm.fail(CLASSIFY, LlmTransientError("503 from provider"))
    response = app.process(QUESTION, request_id="flaky-1")

    assert response.status_code == 200
    assert response.json()["category"] == "match_result"
    assert llm_outcomes(app, "flaky-1") == ["transient_error", "ok"]  # both attempts recorded
    assert samples(app) == 1


def test_invalid_llm_output_is_retried(app: E2E, llm: ControlledLLM) -> None:
    llm.fail(CLASSIFY, INVALID)
    response = app.process(QUESTION, request_id="garbled-1")

    assert response.status_code == 200
    assert llm_outcomes(app, "garbled-1") == ["invalid_output", "ok"]


def test_llm_outage_returns_503_with_retry_after_and_stores_nothing(app: E2E, llm: ControlledLLM) -> None:
    llm.fail(CLASSIFY, *[LlmTransientError("provider down", retry_after=None)] * 3)
    response = app.process(QUESTION, request_id="outage-1")

    assert response.status_code == 503
    assert response.json()["code"] == "llm_unavailable"
    assert response.headers["Retry-After"]
    assert llm_outcomes(app, "outage-1") == ["transient_error"] * 3  # retried up to the limit
    assert samples(app) == 0
    assert 'learnwise_llm_calls_total{model="controlled",outcome="transient_error",purpose="classify"} 3.0' in (
        app.http.get("/metrics").text
    )


def test_persistently_invalid_output_returns_502(app: E2E, llm: ControlledLLM) -> None:
    llm.fail(CLASSIFY, INVALID, INVALID, INVALID)
    response = app.process(QUESTION)

    assert response.status_code == 502
    assert response.json()["code"] == "llm_invalid_output"
    assert samples(app) == 0


def test_rejected_request_fails_fast_without_retrying(app: E2E, llm: ControlledLLM) -> None:
    llm.fail(CLASSIFY, LlmPermanentError("400 bad request"))
    response = app.process(QUESTION, request_id="rejected-1")

    assert response.status_code == 502
    assert response.json()["code"] == "llm_rejected"
    assert llm_outcomes(app, "rejected-1") == ["permanent_error"]  # no retry


def test_slow_llm_hits_the_time_budget(tmp_path: Path) -> None:
    llm = ControlledLLM()
    llm.fail(CLASSIFY, HANG)
    app = E2E(tmp_path / "learnwise.db", llm, process_timeout=0.5).start()
    try:
        started = time.monotonic()
        response = app.process(QUESTION)
        assert time.monotonic() - started < 5  # bounded by the budget, not by the LLM
        assert response.status_code == 503
        assert response.json()["code"] == "llm_unavailable"
        assert samples(app) == 0
    finally:
        app.stop()


def test_real_ollama_adapter_with_ollama_down_returns_503(tmp_path: Path) -> None:
    client = create_ollama_client("http://127.0.0.1:1", timeout=2)  # nothing listens there
    app = E2E(tmp_path / "learnwise.db", OllamaLLMProvider(client, "qwen3:1.7b")).start()
    try:
        response = app.process(QUESTION, request_id="ollama-down")
        assert response.status_code == 503
        assert response.json()["code"] == "llm_unavailable"
        assert set(llm_outcomes(app, "ollama-down")) == {"transient_error"}
    finally:
        app.stop()


def test_no_active_prompt_returns_503(app: E2E, llm: ControlledLLM) -> None:
    app.rows("UPDATE prompt_versions SET status = 'retired'")  # e.g. a bad manual change
    response = app.process(QUESTION)

    assert response.status_code == 503
    assert response.json()["code"] == "no_active_prompt"
    assert llm.calls[CLASSIFY] == 0


def test_invalid_input_is_rejected_before_any_llm_call(app: E2E, llm: ControlledLLM) -> None:
    assert app.http.post("/process", json={"message": ""}).status_code == 422
    assert app.http.post("/process", json={"message": "x" * 2001}).status_code == 422
    assert llm.calls[CLASSIFY] == 0


# === Reviews run in the background; the service can crash at any time =========


def label_earlier_samples(app: E2E) -> None:
    """A first review that only labels samples, so a second one can evaluate."""
    for message in FIRST_BATCH:
        assert app.process(message).status_code == 200
    first = app.request_review().json()["review_id"]
    assert app.wait_for_review(first)["status"] == "completed"


def test_review_request_returns_at_once_and_is_not_duplicated(app: E2E, llm: ControlledLLM) -> None:
    for message in FIRST_BATCH:
        app.process(message)
    llm.fail(JUDGE, HANG)  # keep the review running

    first = app.request_review()
    second = app.request_review()

    assert first.status_code == second.status_code == 202
    assert first.json()["review_id"] == second.json()["review_id"]
    assert app.rows("SELECT COUNT(*) FROM reviews")[0][0] == 1


def test_review_survives_a_crash_and_resumes_without_rejudging(app: E2E, llm: ControlledLLM) -> None:
    for message in FIRST_BATCH:
        app.process(message)
    llm.fail(JUDGE, None, Crash("process dies while judging the 2nd sample"))

    review_id = app.request_review().json()["review_id"]
    app.wait_until(lambda: llm.calls[JUDGE] == 2)  # the crashing call happened
    interrupted = app.http.get(f"/reviews/{review_id}").json()
    assert (interrupted["status"], interrupted["stage"]) == ("running", "judge")
    judged_before = sum(1 for i in interrupted["items"] if i["verdict"])
    assert judged_before == 1  # the first judgment was checkpointed

    app.restart()  # a new process on the same database resumes the review
    done = app.wait_for_review(review_id)

    assert done["status"] == "completed"
    assert done["attempts"] == 2
    assert all(i["verdict"] for i in done["items"])
    assert llm.calls[JUDGE] == len(FIRST_BATCH) + 1  # only the crashed call was repeated


def test_review_that_keeps_crashing_is_failed_after_max_attempts(app: E2E, llm: ControlledLLM) -> None:
    for message in FIRST_BATCH:
        app.process(message)
    llm.fail_always(JUDGE, Crash("poison sample"))

    review_id = app.request_review().json()["review_id"]
    app.wait_until(lambda: llm.calls[JUDGE] == 1)  # attempt 1 crashed
    for attempt in (2, 3):
        app.restart()
        app.wait_until(lambda attempt=attempt: llm.calls[JUDGE] == attempt)
    app.restart()  # attempt 4 is over the limit: recovery fails the review

    review = app.wait_for_review(review_id)
    assert review["status"] == "failed"
    assert review["error"] == "gave up after 3 attempts"
    assert llm.calls[JUDGE] == 3


def test_llm_failure_during_a_review_fails_it_and_rejects_the_candidate(app: E2E, llm: ControlledLLM) -> None:
    label_earlier_samples(app)
    for message in SECOND_BATCH:
        app.process(message)
    # From now on, classify calls are the review's evaluation of the candidate.
    llm.fail(CLASSIFY, LlmPermanentError("400 refused"))

    review_id = app.request_review().json()["review_id"]
    review = app.wait_for_review(review_id)

    assert review["status"] == "failed"
    assert "LlmPermanentError" in review["error"]
    trace = app.http.get(f"/reviews/{review_id}/trace").json()
    assert trace["prompt_change"]["candidate_status"] == "rejected"  # compensated
    assert trace["decision"]["outcome"] == "failed"
    assert app.process("Is Saka injured?").json()["prompt_version"] == 1  # v1 still serves


def test_transient_errors_during_a_review_are_retried(app: E2E, llm: ControlledLLM) -> None:
    label_earlier_samples(app)
    for message in SECOND_BATCH:
        app.process(message)
    llm.fail(JUDGE, LlmTransientError("busy"), INVALID)

    review = app.wait_for_review(app.request_review().json()["review_id"])

    assert review["status"] == "completed"
    assert review["promoted"] is True
    outcomes = [c["outcome"] for c in app.http.get(f"/reviews/{review['review_id']}/trace").json()["llm_calls"]]
    assert outcomes[:3] == ["transient_error", "invalid_output", "ok"]
