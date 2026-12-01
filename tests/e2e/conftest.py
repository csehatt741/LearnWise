"""End-to-end harness: the real app (HTTP API, SQLite file, background review
jobs, logging, metrics) with only the LLM replaced by a controllable fake."""

import asyncio
import sqlite3
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from learnwise.app_host.container import LLMProviders
from learnwise.app_host.main import create_app
from learnwise.app_host.settings import Settings
from learnwise.application.clients import LLMProvider, LlmReply
from learnwise.application.retry import RetryPolicy
from learnwise.application.services import ReviewSettings
from learnwise.infrastructure.llm import FakeLLMProvider, FaultInjection

# What a scripted fault does when its call comes.
INVALID = "invalid-output"  # a reply that is not the requested JSON
HANG = "hang"  # never answers (until the time budget runs out)

# The output schema identifies the kind of call.
CLASSIFY = "ClassificationOutput"  # /process, and a review's evaluation
JUDGE = "JudgmentOutput"
PROPOSE = "PromptProposalOutput"


class Crash(Exception):
    """An unexpected error (a bug, the process dying): not an LLM error."""


class ControlledLLM:
    """The deterministic fake LLM, plus faults scripted per call kind:
    `llm.fail(JUDGE, Crash(), LlmTransientError(...), ...)` makes the next judge
    calls fail in that order; later calls behave normally again."""

    model = "controlled"

    def __init__(self, latency_seconds: float = 0.0) -> None:
        self._fake = FakeLLMProvider(FaultInjection(latency_seconds=latency_seconds))
        self._faults: dict[str, list[object]] = defaultdict(list)
        self.calls: Counter[str] = Counter()

    def fail(self, kind: str, *faults: object) -> None:
        self._faults[kind].extend(faults)

    def fail_always(self, kind: str, fault: object) -> None:
        self._faults[kind] = _Always(fault)  # type: ignore[assignment]

    async def generate_structured(
        self, *, system_prompt: str, user_prompt: str, json_schema: dict[str, Any]
    ) -> LlmReply:
        kind = json_schema.get("title", "")
        self.calls[kind] += 1
        queue = self._faults.get(kind)
        fault = queue.pop(0) if queue else None
        if isinstance(fault, BaseException):
            raise fault
        if fault == INVALID:
            return LlmReply(content="I cannot answer in JSON.", model=self.model)
        if fault == HANG:
            await asyncio.sleep(3600)
        reply = await self._fake.generate_structured(
            system_prompt=system_prompt, user_prompt=user_prompt, json_schema=json_schema
        )
        return LlmReply(reply.content, self.model, reply.input_tokens, reply.output_tokens)


class _Always(list):
    """A fault queue that never runs out."""

    def __init__(self, fault: object) -> None:
        super().__init__([fault])

    def pop(self, index: int = -1) -> object:  # noqa: ARG002 - same fault every time
        return self[0]


class E2E:
    """One deployment of the service on one database file. `restart()` stops it
    (like the process dying) and starts a new one on the same database."""

    def __init__(
        self,
        database: Path,
        llm: LLMProvider,
        process_timeout: float = 5.0,
    ) -> None:
        fast = RetryPolicy(max_attempts=3, base_delay=0, max_delay=0, total_timeout=process_timeout)
        self.database = database
        self.settings = Settings(
            database_path=str(database),
            process_retry_policy=fast,
            review=ReviewSettings(retry_policy=RetryPolicy(max_attempts=3, base_delay=0, max_delay=0)),
            log_level="WARNING",
        )
        self.llm = llm
        self.client: TestClient | None = None

    def start(self) -> "E2E":
        self.client = TestClient(create_app(self.settings, LLMProviders(self.llm, self.llm)))
        self.client.__enter__()
        return self

    def stop(self) -> None:
        if self.client is not None:
            self.client.__exit__(None, None, None)
            self.client = None

    def restart(self) -> None:
        self.stop()
        self.start()

    @property
    def http(self) -> TestClient:
        assert self.client is not None
        return self.client

    # --- requests -----------------------------------------------------------

    def process(self, message: str, key: str | None = None, request_id: str | None = None) -> httpx.Response:
        headers = {}
        if key:
            headers["Idempotency-Key"] = key
        if request_id:
            headers["X-Request-ID"] = request_id
        return self.http.post("/process", json={"message": message}, headers=headers)

    def request_review(self) -> httpx.Response:
        return self.http.post("/reviews")

    def wait_for_review(self, review_id: str, timeout: float = 10.0) -> dict[str, Any]:
        """Poll until the review finishes or stops making progress (a crashed job)."""
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            review = self.http.get(f"/reviews/{review_id}").json()
            if review["status"] in ("completed", "failed"):
                return review
            last = review
            time.sleep(0.02)
        return last or {}

    def wait_until(self, condition: Callable[[], bool], timeout: float = 10.0) -> None:
        """Wait for background work to reach a point (e.g. a job crashed), then a
        moment more so it has finished handling it."""
        deadline = time.monotonic() + timeout
        while not condition():
            assert time.monotonic() < deadline, "background work did not get there in time"
            time.sleep(0.01)
        time.sleep(0.05)

    # --- the database, read directly ---------------------------------------

    def rows(self, sql: str, *params: object) -> list[tuple]:
        with sqlite3.connect(self.database) as conn:
            return conn.execute(sql, params).fetchall()


@pytest.fixture
def llm() -> ControlledLLM:
    return ControlledLLM()


@pytest.fixture
def app(tmp_path: Path, llm: ControlledLLM) -> Iterator[E2E]:
    e2e = E2E(tmp_path / "learnwise.db", llm).start()
    yield e2e
    e2e.stop()
