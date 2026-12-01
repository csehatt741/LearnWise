"""Regenerate the /process examples in examples/process/ from the real service:

    uv run python examples/generate.py

Runs the app in-process (HTTP API, SQLite in a temporary folder, background
review jobs) with the fake LLM provider. Failure cases use its fault injection,
so no real LLM is needed and every example is a real request and response.
(The session log and review trace come from record_session.py.)
"""

import json
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from learnwise.app_host.demo import FIRST_BATCH, SECOND_BATCH
from learnwise.app_host.main import create_app
from learnwise.app_host.settings import Settings
from learnwise.application.retry import RetryPolicy
from learnwise.application.services import ReviewSettings
from learnwise.infrastructure.llm import FaultInjection

HERE = Path(__file__).resolve().parent
RESPONSE_HEADERS = ("x-request-id", "retry-after", "location")


@contextmanager
def service(folder: Path, name: str, provider: str = "fake", **faults: float) -> Iterator[TestClient]:
    """The service on its own database, with the fake LLM (or none) and optional faults."""
    fast = RetryPolicy(max_attempts=3, base_delay=0.01, max_delay=0.05)
    settings = Settings(
        database_path=str(folder / f"{name}.db"),
        llm_provider=provider,  # type: ignore[arg-type]
        fake_faults=FaultInjection(**faults),
        process_retry_policy=fast,
        review=ReviewSettings(retry_policy=fast),
        log_level="CRITICAL",  # failures here are intended; keep the output clean
    )
    with TestClient(create_app(settings)) as client:
        yield client


def call(
    client: TestClient,
    title: str,
    description: str,
    body: dict[str, Any],
    request_id: str,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Send one POST /process and record it as an example."""
    headers = {"Content-Type": "application/json", "X-Request-ID": request_id}
    if idempotency_key is not None:
        headers["Idempotency-Key"] = idempotency_key
    response = client.post("/process", json=body, headers=headers)
    curl = " ".join(
        ["curl -i -X POST http://127.0.0.1:8000/process"]
        + [f"-H '{k}: {v}'" for k, v in headers.items()]
        + [f"-d '{json.dumps(body)}'"]
    )
    return {
        "title": title,
        "description": description,
        "request": {"method": "POST", "path": "/process", "headers": headers, "body": body},
        "response": {
            "status": response.status_code,
            "headers": {k: v for k, v in response.headers.items() if k in RESPONSE_HEADERS},
            "body": response.json(),
        },
        "curl": curl,
    }


def process_examples(folder: Path) -> tuple[list[tuple[str, dict[str, Any]]], dict[str, Any]]:
    """The /process examples, and the trace of the review that runs between 6 and 7."""
    examples: list[tuple[str, dict[str, Any]]] = []
    with service(folder, "main") as client:
        examples.append(("01-classified-match-result", call(
            client, "Classified: match result",
            "A football question is classified with the active prompt (v1) and stored as a sample.",
            {"message": "Who won the Champions League final in 2024?"}, "example-01",
        )))
        examples.append(("02-classified-with-idempotency-key", call(
            client, "Classified, with an Idempotency-Key",
            "The caller sends an Idempotency-Key so it can safely retry if the response is lost.",
            {"message": "How many goals did Haaland score last season?"}, "example-02", "order-1001",
        )))
        examples.append(("03-idempotent-retry", call(
            client, "Retry with the same Idempotency-Key",
            "The same request again (e.g. after a timeout): the original sample is returned, "
            "the LLM is not called again and nothing new is stored.",
            {"message": "How many goals did Haaland score last season?"}, "example-03", "order-1001",
        )))
        examples.append(("04-idempotency-conflict", call(
            client, "Idempotency-Key reused for another message (409)",
            "A key identifies one request; reusing it for a different message is rejected.",
            {"message": "Where does Arsenal play its home games?"}, "example-04", "order-1001",
        )))
        examples.append(("05-validation-error", call(
            client, "Invalid input (422)",
            "An empty message is rejected before any LLM call.",
            {"message": ""}, "example-05",
        )))
        examples.append(("06-blind-spot-before-review", call(
            client, "Misclassified before a review",
            "The fake classifier's deliberate blind spot: injury questions come out as 'other' "
            "with prompt v1. A review finds and fixes this (see review-trace.json).",
            {"message": "Is Mbappe's injury serious?"}, "example-06",
        )))
        trace = run_reviews(client)
        examples.append(("07-classified-after-promotion", call(
            client, "Correct after the review promoted prompt v2",
            "The same kind of question after the review: classified as player_information "
            "with the promoted prompt v2.",
            {"message": "Is Mbappe's injury serious?"}, "example-07",
        )))

    with service(folder, "outage", failure_rate=1.0) as client:
        examples.append(("08-llm-unavailable", call(
            client, "LLM provider down (503 + Retry-After)",
            "Every attempt fails like an outage. The service retries with backoff, then gives up "
            "within its time budget: 503 with Retry-After, nothing stored.",
            {"message": "Who won the final?"}, "example-08",
        )))
    with service(folder, "invalid", invalid_output_rate=1.0) as client:
        examples.append(("09-llm-invalid-output", call(
            client, "LLM keeps returning unusable output (502)",
            "The reply never matches the JSON schema; after retries the request fails with 502.",
            {"message": "Who won the final?"}, "example-09",
        )))
    with service(folder, "unconfigured", provider="none") as client:
        examples.append(("10-llm-not-configured", call(
            client, "No LLM provider configured (502)",
            "The provider rejects the call (here: none configured). Permanent errors are not retried.",
            {"message": "Who won the final?"}, "example-10",
        )))
    return examples, trace


def run_reviews(client: TestClient) -> dict[str, Any]:
    """Label samples with a first review, then run a second one that promotes a
    better prompt. Returns the full trace of the second review."""
    for message in FIRST_BATCH:
        client.post("/process", json={"message": message})
    wait(client, client.post("/reviews").headers["location"])
    for message in SECOND_BATCH:
        client.post("/process", json={"message": message})
    location = client.post("/reviews").headers["location"]
    review = wait(client, location)
    assert review["promoted"], review
    return client.get(f"{location}/trace").json()


def wait(client: TestClient, location: str) -> dict[str, Any]:
    deadline = time.monotonic() + 30
    while (review := client.get(location).json())["status"] not in ("completed", "failed"):
        if time.monotonic() > deadline:
            raise TimeoutError(f"review did not finish: {review}")
        time.sleep(0.02)
    return review


def generate(out_dir: Path = HERE) -> dict[str, Any]:
    """Write the /process examples into `out_dir/process`; returns them (and the
    review trace of this run) for checking."""
    (out_dir / "process").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        examples, trace = process_examples(Path(folder))
    for name, example in examples:
        (out_dir / "process" / f"{name}.json").write_text(
            json.dumps(example, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    # The committed review-trace.json comes from record_session.py (same session as session.log).
    return {"process": dict(examples), "review_trace": trace}


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    result = generate(out)
    for name, example in result["process"].items():
        print(f"{example['response']['status']}  {name}")
