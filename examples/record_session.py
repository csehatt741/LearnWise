"""Record one service session: its logs (examples/session.log) and the full
trace of the review that promoted a new prompt (examples/review-trace.json):

    uv run python examples/record_session.py

Starts ONE real server (uvicorn, real HTTP, SQLite in a temporary folder),
configured from environment variables like production, with the fake LLM:
10% of LLM calls fail like an outage (seeded), and `#outage` / `#invalid` in a
message force a failure for that request. Then it sends a realistic sequence of
requests (successes, retries, conflicts, invalid input, provider failures, two
reviews) and shuts the server down. Every log line from `app.started` to
`app.stopped` is written to the log file as JSON. The review trace comes from
the same session, so its ids match the log.
"""

import json
import os
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import uvicorn

from learnwise.app_host.demo import FIRST_BATCH, INJURY_QUESTION, SECOND_BATCH
from learnwise.app_host.main import create_app
from learnwise.app_host.settings import Settings

HERE = Path(__file__).resolve().parent
FAILURE_RATE = "0.1"
SEED = "5"  # reproducible; with 10% outages some calls are retried (any seed tells the same story)


Session = tuple[list[tuple[str, int]], dict[str, Any]]


def record_session(
    log_file: Path = HERE / "session.log", trace_file: Path = HERE / "review-trace.json"
) -> Session:
    """Run the session; returns (what, status) for every request sent, and the
    promoting review's trace (also written to `trace_file`)."""
    log_file = log_file.resolve()
    log_file.unlink(missing_ok=True)
    cwd = Path.cwd()
    with tempfile.TemporaryDirectory() as folder:
        # A relative database path (inside the temporary folder), so the committed
        # log shows "learnwise.db" rather than a machine-specific path.
        os.chdir(folder)
        try:
            sent, trace = _run(log_file)
        finally:
            os.chdir(cwd)
    trace_file.write_text(json.dumps(trace, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return sent, trace


def _run(log_file: Path) -> Session:
    """One server, configured from environment variables, serving real HTTP."""
    settings = Settings.from_env(
        {
            "LEARNWISE_DATABASE_PATH": "learnwise.db",
            "LEARNWISE_LLM_PROVIDER": "fake",
            "LEARNWISE_FAKE_FAILURE_RATE": FAILURE_RATE,
            "LEARNWISE_FAKE_SEED": SEED,
            "LEARNWISE_LOG_FORMAT": "json",
            "LEARNWISE_LOG_LEVEL": "INFO",
            "LEARNWISE_LOG_FILE": str(log_file),
        }
    )
    port = _free_port()
    config = uvicorn.Config(
        create_app(settings), host="127.0.0.1", port=port, access_log=False, log_level="warning"
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        _wait_until_started(server)
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30) as client:
            return _traffic(client)
    finally:
        server.should_exit = True  # graceful shutdown: the lifespan closes the app
        thread.join(timeout=30)


def _traffic(client: httpx.Client) -> Session:
    sent: list[tuple[str, int]] = []

    def process(what: str, message: str, request_id: str, key: str | None = None) -> httpx.Response:
        headers = {"X-Request-ID": request_id}
        if key:
            headers["Idempotency-Key"] = key
        response = client.post("/process", json={"message": message}, headers=headers)
        sent.append((what, response.status_code))
        return response

    def review(what: str, request_id: str) -> dict[str, Any]:
        accepted = client.post("/reviews", headers={"X-Request-ID": request_id})
        sent.append((what, accepted.status_code))
        location = accepted.headers["location"]
        deadline = time.monotonic() + 30
        while (body := client.get(location).json())["status"] not in ("completed", "failed"):
            if time.monotonic() > deadline:
                raise TimeoutError(body)
            time.sleep(0.05)
        return body

    sent.append(("health check", client.get("/health").status_code))
    process("classify", FIRST_BATCH[0], "session-01")
    process("classify with Idempotency-Key", FIRST_BATCH[1], "session-02", key="order-1001")
    process("retry, same Idempotency-Key", FIRST_BATCH[1], "session-03", key="order-1001")
    process("key reused for another message", FIRST_BATCH[2], "session-04", key="order-1001")
    sent.append(("invalid input", client.post("/process", json={"message": ""}, headers={"X-Request-ID": "session-05"}).status_code))
    for n, message in enumerate(FIRST_BATCH[2:], start=6):
        process("classify", message, f"session-{n:02d}")
    process("provider outage (#outage)", "Who won the final? #outage", "session-10")
    process("unusable output (#invalid)", "Who won the final? #invalid", "session-11")

    first = review("start review 1", "session-12")
    for n, message in enumerate(SECOND_BATCH, start=13):
        process("classify", message, f"session-{n:02d}")
    accepted = client.post("/reviews", headers={"X-Request-ID": "session-17"})
    sent.append(("start review 2", accepted.status_code))
    again = client.post("/reviews", headers={"X-Request-ID": "session-18"})
    sent.append(("start review 2 again (same review returned)", again.status_code))
    location = accepted.headers["location"]
    deadline = time.monotonic() + 30
    while (second := client.get(location).json())["status"] not in ("completed", "failed"):
        if time.monotonic() > deadline:
            raise TimeoutError(second)
        time.sleep(0.05)
    process("classify after promotion", INJURY_QUESTION, "session-19")

    trace = client.get(f"{location}/trace", headers={"X-Request-ID": "session-20"})
    sent.append(("review trace", trace.status_code))
    sent.append(("stats", client.get("/stats", headers={"X-Request-ID": "session-21"}).status_code))
    sent.append(("metrics", client.get("/metrics", headers={"X-Request-ID": "session-22"}).status_code))

    assert first["status"] == "completed", first
    assert second["promoted"] is True, second
    assert accepted.json()["review_id"] == again.json()["review_id"]
    return sent, trace.json()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_until_started(server: uvicorn.Server) -> None:
    deadline = time.monotonic() + 30
    while not server.started:
        if time.monotonic() > deadline:
            raise TimeoutError("server did not start")
        time.sleep(0.02)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    sent, _ = record_session(out / "session.log", out / "review-trace.json")
    for what, status in sent:
        print(f"{status}  {what}")
    print(f"\nsession logs and review trace written to {out}")
