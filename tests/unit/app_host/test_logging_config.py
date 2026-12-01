import json
import logging
import sys

from learnwise.app_host.logging_config import JsonFormatter, TextFormatter
from learnwise.application.observability import bind


def record(event: str | None = "process.classified", **fields: object) -> logging.LogRecord:
    rec = logging.LogRecord("learnwise.test", logging.INFO, __file__, 1, event or "plain message", (), None)
    if event:
        rec.event = event
        rec.fields = fields
    return rec


def test_json_lines_carry_event_fields_and_context() -> None:
    with bind(request_id="req-1"):
        line = JsonFormatter().format(record(sample_id="s1", category="match_result"))
    entry = json.loads(line)
    assert entry["event"] == "process.classified"
    assert entry["request_id"] == "req-1"
    assert (entry["sample_id"], entry["category"]) == ("s1", "match_result")
    assert entry["level"] == "INFO" and entry["logger"] == "learnwise.test"
    assert entry["ts"].endswith("+00:00")


def test_plain_log_messages_become_msg() -> None:
    entry = json.loads(JsonFormatter().format(record(event=None)))
    assert entry["msg"] == "plain message" and "event" not in entry


def test_exceptions_are_included() -> None:
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        rec = record()
        rec.exc_info = sys.exc_info()
    assert "RuntimeError: boom" in json.loads(JsonFormatter().format(rec))["exception"]


def test_text_format_is_readable() -> None:
    with bind(review_id="rev-1", stage="judge"):
        line = TextFormatter().format(record("review.judged", verdict="incorrect"))
    assert "review.judged" in line
    assert "review_id=rev-1" in line and "stage=judge" in line and "verdict=incorrect" in line
