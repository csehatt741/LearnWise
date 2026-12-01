"""Log configuration: one JSON object per line (production), or readable text.

Every line carries the correlation context (`request_id`, `review_id`, `stage`)
and, for structured events, the `event` name and its fields. Example:

    {"ts": "2026-12-01T14:16:04.677Z", "level": "INFO", "logger": "...",
     "event": "process.classified", "request_id": "9f3c...", "sample_id": "...",
     "category": "match_result", "prompt_version": 1, "duration_ms": 412.3}
"""

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any, Literal

from learnwise.application.observability import current

LogFormat = Literal["json", "text"]


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
        }
        event = getattr(record, "event", None)
        if event:
            entry["event"] = event
        else:
            entry["msg"] = record.getMessage()
        entry.update(_context(record))
        entry.update(getattr(record, "fields", None) or {})
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, UTC).strftime("%H:%M:%S.%f")[:-3]
        event = getattr(record, "event", None) or record.getMessage()
        fields = {**_context(record), **(getattr(record, "fields", None) or {})}
        details = " ".join(f"{key}={value}" for key, value in fields.items() if value is not None)
        line = f"{ts} {record.levelname:<7} {event} {details}".rstrip()
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


def _context(record: logging.LogRecord) -> dict[str, str]:
    """The context captured when the event was logged; for plain log calls
    (no captured context) the context at format time."""
    captured = getattr(record, "context", None)
    return captured if captured is not None else current()


def configure_logging(
    log_format: LogFormat = "json", level: str = "INFO", log_file: str | None = None
) -> None:
    """Route all `learnwise` logs (and uvicorn's errors) to stderr or a file."""
    handler: logging.Handler = (
        logging.FileHandler(log_file, encoding="utf-8") if log_file else logging.StreamHandler(sys.stderr)
    )
    handler.setFormatter(JsonFormatter() if log_format == "json" else TextFormatter())

    app_logger = logging.getLogger("learnwise")
    for old in list(app_logger.handlers):
        app_logger.removeHandler(old)
        old.close()
    app_logger.addHandler(handler)
    app_logger.setLevel(level.upper())

    # The request middleware logs every request with its id; uvicorn's access log would duplicate it.
    logging.getLogger("uvicorn.access").disabled = True
