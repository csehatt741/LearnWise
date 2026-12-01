"""Request correlation and request logging/metrics.

Every request gets an id: the caller's `X-Request-ID` if it is a sane value,
otherwise a new one. It is bound to the context for everything the request
does (log lines, recorded LLM calls) and returned in the `X-Request-ID`
response header, so a caller can quote it when something goes wrong.
"""

import logging
import re
import time
from uuid import uuid4

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from learnwise.application.observability import bind, log_event
from learnwise.infrastructure.observability import Metrics

logger = logging.getLogger(__name__)

REQUEST_ID_HEADER = "x-request-id"
_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")


class RequestContextMiddleware:
    """Pure ASGI middleware (no BaseHTTPMiddleware), so context set here is seen
    by the route handler and everything it awaits."""

    def __init__(self, app: ASGIApp, metrics: Metrics | None = None) -> None:
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = _request_id(scope)
        status = 500  # unless a response starts, the request failed

        async def send_with_request_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = [*message.get("headers", []), (REQUEST_ID_HEADER.encode(), request_id.encode())]
                message = {**message, "headers": headers}
            await send(message)

        started = time.perf_counter()
        with bind(request_id=request_id):
            try:
                await self.app(scope, receive, send_with_request_id)
            finally:
                seconds = time.perf_counter() - started
                route = getattr(scope.get("route"), "path", None) or "unmatched"
                log_event(
                    logger,
                    "http.request",
                    logging.ERROR if status >= 500 else logging.WARNING if status >= 400 else logging.INFO,
                    method=scope["method"],
                    route=route,
                    status=status,
                    duration_ms=round(seconds * 1000, 1),
                )
                if self.metrics is not None:
                    self.metrics.observe_http(scope["method"], route, status, seconds)


def _request_id(scope: Scope) -> str:
    for name, value in scope.get("headers", []):
        if name == REQUEST_ID_HEADER.encode():
            candidate = value.decode("latin-1")
            if _VALID_REQUEST_ID.match(candidate):
                return candidate
            break
    return uuid4().hex
