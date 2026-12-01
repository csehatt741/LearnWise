"""End-to-end demo without a real LLM: `uv run python -m learnwise.app_host.demo`

Runs the real app in-process (HTTP API, SQLite in a temporary folder,
background review jobs) with the fake LLM provider, and shows:

1. classification over POST /process, including an idempotent retry;
2. the improvement loop: a blind spot (injury questions) is found by a review,
   a better prompt is proposed, evaluated on earlier samples and promoted;
3. failure handling: a provider outage (503 + Retry-After) and unusable
   output (502), using the fake provider's fault injection.

Observability artifacts (see docs/observability/):

    uv run python -m learnwise.app_host.demo --log-file session.log \
        --trace-file review-trace.json --fault-rate 0.1 --seed 3

`--log-file` writes the session's JSON logs, `--trace-file` the full trace of
the promoting review (GET /reviews/{id}/trace), and `--fault-rate` makes that
share of LLM calls fail like an outage, so retries show up in the logs.
"""

import argparse
import json
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from learnwise.app_host.main import create_app
from learnwise.app_host.settings import Settings
from learnwise.application.retry import RetryPolicy
from learnwise.application.services import ReviewSettings
from learnwise.infrastructure.llm import FaultInjection

FIRST_BATCH = [
    "Who won the Champions League final in 2024?",
    "How many goals did Haaland score last season?",
    "Where does Arsenal play its home games?",
    "Is Mbappe's injury serious?",
    "What is the capital of France?",
    "Who is the manager of Real Madrid?",
]
SECOND_BATCH = [
    "Did Liverpool beat Chelsea yesterday?",
    "When will Saka recover from his injury?",
    "How old is Lamine Yamal?",
    "What is the weather in Madrid?",
]
INJURY_QUESTION = "Is Mbappe's injury serious?"


@dataclass
class DemoResult:
    trace: dict[str, Any]
    injury_before: dict[str, Any]
    injury_after: dict[str, Any]
    first_review: dict[str, Any]
    second_review: dict[str, Any]
    outage: tuple[int, dict[str, Any], str | None]
    invalid_output: tuple[int, dict[str, Any]]


def run_demo(
    say: Callable[[str], None] = print,
    log_file: Path | None = None,
    trace_file: Path | None = None,
    faults: FaultInjection = FaultInjection(),
) -> DemoResult:
    if log_file is not None:
        log_file.unlink(missing_ok=True)  # one session per file
    logs = _Logs(log_file)
    with tempfile.TemporaryDirectory() as folder:
        settings = _settings(Path(folder) / "demo.db", faults, logs)
        with TestClient(create_app(settings)) as client:
            say("== 1. Classification (POST /process) ==")
            answers = {m: _process(client, m, say) for m in FIRST_BATCH}
            retry = client.post(
                "/process", json={"message": FIRST_BATCH[0]}, headers={"Idempotency-Key": "demo"}
            )
            again = client.post(
                "/process", json={"message": FIRST_BATCH[0]}, headers={"Idempotency-Key": "demo"}
            )
            say(f"   retry with the same Idempotency-Key returns the same sample: "
                f"{retry.json()['sample_id'] == again.json()['sample_id']}")

            say("\n== 2. Improvement loop (POST /reviews, GET /reviews/{id}) ==")
            first = _review(client, say)
            say("   (the first review only labels samples: nothing earlier to evaluate on)")
            for message in SECOND_BATCH:
                _process(client, message, say)
            second = _review(client, say)
            after = _process(client, INJURY_QUESTION, say)
            trace = client.get(f"/reviews/{second['review_id']}/trace").json()
            if trace_file is not None:
                trace_file.write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
                say(f"   full review trace written to {trace_file}")

        say("\n== 3. Failure handling (fake provider fault injection) ==")
        outage = _faulty_process(Path(folder) / "outage.db", FaultInjection(failure_rate=1.0), logs)
        say(f"   provider outage   -> {outage.status_code} {outage.json()['code']}, "
            f"Retry-After: {outage.headers.get('Retry-After')}")
        invalid = _faulty_process(
            Path(folder) / "invalid.db", FaultInjection(invalid_output_rate=1.0), logs
        )
        say(f"   unusable output   -> {invalid.status_code} {invalid.json()['code']}")
        if log_file is not None:
            say(f"\nsession logs (JSON lines) written to {log_file}")

    return DemoResult(
        trace=trace,
        injury_before=answers[INJURY_QUESTION],
        injury_after=after,
        first_review=first,
        second_review=second,
        outage=(outage.status_code, outage.json(), outage.headers.get("Retry-After")),
        invalid_output=(invalid.status_code, invalid.json()),
    )


@dataclass(frozen=True)
class _Logs:
    file: Path | None

    @property
    def level(self) -> str:
        # Without a log file the demo stays quiet: its narrative goes to stdout.
        return "INFO" if self.file is not None else "WARNING"


def _settings(database: Path, faults: FaultInjection, logs: _Logs) -> Settings:
    return Settings(
        database_path=str(database),
        llm_provider="fake",
        fake_faults=faults,
        process_retry_policy=RetryPolicy(max_attempts=3, base_delay=0.01, max_delay=0.05),
        review=ReviewSettings(retry_policy=RetryPolicy(max_attempts=3, base_delay=0.01, max_delay=0.05)),
        log_format="json",
        log_level=logs.level,
        log_file=str(logs.file) if logs.file else None,
    )


def _process(client: TestClient, message: str, say: Callable[[str], None]) -> dict[str, Any]:
    body = client.post("/process", json={"message": message}).json()
    say(f"   v{body['prompt_version']}  {body['category']:<20} {message}")
    return body


def _review(client: TestClient, say: Callable[[str], None]) -> dict[str, Any]:
    accepted = client.post("/reviews")
    location = accepted.headers["Location"]
    say(f"   review requested -> {accepted.status_code}, Location: {location.split('/', 3)[-1]}")
    deadline = time.monotonic() + 30
    while True:
        review = client.get(location).json()
        if review["status"] in ("completed", "failed") or time.monotonic() > deadline:
            break
        time.sleep(0.02)
    errors = [i for i in review["items"] if i["verdict"] == "incorrect"]
    say(f"   review {review['status']}: {review['reason'] or review['error']}")
    for item in errors:
        say(f"     judge: {item['input']!r} was {item['output']}, expected {item['expected']}")
    return review


def _faulty_process(database: Path, faults: FaultInjection, logs: _Logs) -> Any:
    with TestClient(create_app(_settings(database, faults, logs))) as client:
        return client.post("/process", json={"message": "Who won the final?"})


def main() -> None:
    parser = argparse.ArgumentParser(description="LearnWise end-to-end demo (fake LLM).")
    parser.add_argument("--log-file", type=Path, help="write the session's JSON logs here")
    parser.add_argument("--trace-file", type=Path, help="write the promoting review's trace here")
    parser.add_argument("--fault-rate", type=float, default=0.0, help="share of LLM calls that fail")
    parser.add_argument("--seed", type=int, default=None, help="seed for reproducible faults")
    args = parser.parse_args()
    run_demo(
        log_file=args.log_file,
        trace_file=args.trace_file,
        faults=FaultInjection(failure_rate=args.fault_rate, seed=args.seed),
    )


if __name__ == "__main__":
    main()
