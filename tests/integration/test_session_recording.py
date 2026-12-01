"""examples/record_session.py runs one real server session; its log and review
trace are committed examples. This records a fresh session and checks what the
log and trace must show."""

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

RECORDER = Path(__file__).resolve().parents[2] / "examples" / "record_session.py"


@pytest.fixture(scope="module")
def session(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    spec = importlib.util.spec_from_file_location("examples_record_session", RECORDER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path_factory.mktemp("session")
    sent, trace = module.record_session(out / "session.log", out / "review-trace.json")
    lines = [json.loads(line) for line in (out / "session.log").read_text(encoding="utf-8").splitlines()]
    return {"sent": sent, "trace": trace, "lines": lines, "out": out}


def by_request(session: dict[str, Any], request_id: str) -> list[dict[str, Any]]:
    return [line for line in session["lines"] if line.get("request_id") == request_id]


def test_the_log_covers_exactly_one_session(session) -> None:
    events = [line["event"] for line in session["lines"]]
    assert events[0] == "app.started" and events[-1] == "app.stopped"
    assert events.count("app.started") == events.count("app.stopped") == 1
    started = session["lines"][0]
    assert started["llm_provider"] == "fake" and started["database"] == "learnwise.db"


def test_requests_got_the_expected_answers(session) -> None:
    statuses = dict(session["sent"])
    assert statuses["key reused for another message"] == 409
    assert statuses["invalid input"] == 422
    assert statuses["provider outage (#outage)"] == 503
    assert statuses["unusable output (#invalid)"] == 502
    assert statuses["classify after promotion"] == 200
    assert {s for what, s in session["sent"] if what == "classify"} == {200}


def test_a_request_can_be_followed_by_its_id(session) -> None:
    assert [line["event"] for line in by_request(session, "session-03")] == ["process.replayed", "http.request"]
    outage = by_request(session, "session-10")
    assert [line["event"] for line in outage].count("retry") == 2
    assert outage[-1]["event"] == "http.request" and outage[-1]["status"] == 503


def test_the_trace_is_the_promoting_review_from_the_log(session) -> None:
    trace = session["trace"]
    assert trace["decision"]["outcome"] == "promoted"
    assert "+Questions about injuries are player_information." in trace["prompt_change"]["diff"]
    review_lines = [line for line in session["lines"] if line.get("review_id") == trace["review_id"]]
    events = {line["event"] for line in review_lines}
    assert {"review.requested", "review.judged", "review.candidate_proposed", "review.evaluated", "review.decided"} <= events
    assert (session["out"] / "review-trace.json").is_file()


def test_no_message_text_is_logged(session) -> None:
    text = (session["out"] / "session.log").read_text(encoding="utf-8")
    assert "Mbappe" not in text and "Champions League" not in text
