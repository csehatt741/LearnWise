"""Correlation context and structured log events.

`bind(request_id=..., review_id=..., stage=...)` sets context for a block of
code (and the tasks it starts). Log lines and recorded LLM calls pick it up,
so everything that happened for one request or one review can be found by id.

Log events carry an `event` name and structured fields; the host's formatter
renders them (e.g. as JSON). Never put user message text or prompt content in
fields: ids, categories, sizes and timings only.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)
_review_id: ContextVar[str | None] = ContextVar("review_id", default=None)
_stage: ContextVar[str | None] = ContextVar("stage", default=None)

_VARS = {"request_id": _request_id, "review_id": _review_id, "stage": _stage}


@contextmanager
def bind(**fields: Any) -> Iterator[None]:
    """Set correlation fields (`request_id`, `review_id`, `stage`) for the block."""
    tokens = []
    for name, value in fields.items():
        var = _VARS[name]  # KeyError for unknown names: a typo must not pass silently
        tokens.append((var, var.set(None if value is None else str(value))))
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


def current() -> dict[str, str]:
    """The correlation fields that are set, e.g. {"request_id": "..."}."""
    return {name: value for name, var in _VARS.items() if (value := var.get()) is not None}


def log_event(
    logger: logging.Logger, event: str, level: int = logging.INFO, **fields: Any
) -> None:
    """Log a structured event: `event` is a stable name, `fields` its data.

    The correlation context is captured now, with the record, so it is right
    even if the record is formatted later (queued handlers, test capture)."""
    logger.log(level, event, extra=event_extra(event, **fields))


def event_extra(event: str, **fields: Any) -> dict[str, Any]:
    """`extra` for a log call: the event name, its fields and the current context."""
    return {"event": event, "fields": fields, "context": current()}
