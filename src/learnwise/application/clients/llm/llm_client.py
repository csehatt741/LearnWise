import logging
import time
from datetime import UTC, datetime
from uuid import uuid4

from pydantic import BaseModel, ValidationError

from learnwise.application import observability
from learnwise.application.clients.llm.errors import (
    LlmError,
    LlmInvalidOutputError,
    LlmTransientError,
)
from learnwise.application.clients.llm.llm_call_log import (
    LlmCall,
    LlmCallLog,
    LlmOutcome,
    LlmPurpose,
    NullLlmCallLog,
)
from learnwise.application.clients.llm.llm_provider import LLMProvider, LlmReply

logger = logging.getLogger(__name__)


class LLMClient:
    """Asks the LLM for structured output and validates the reply.

    Validation happens here, once, for every provider: callers either get an
    instance of `output_type` or an `LlmError`. Every call is timed, logged
    (`llm.call`) and recorded in the call log with the current correlation ids.
    """

    def __init__(self, provider: LLMProvider, call_log: LlmCallLog = NullLlmCallLog()) -> None:
        self._provider = provider
        self._call_log = call_log

    async def generate[M: BaseModel](
        self, *, system_prompt: str, user_prompt: str, output_type: type[M], purpose: LlmPurpose
    ) -> M:
        started = time.perf_counter()
        reply: LlmReply | None = None
        try:
            reply = await self._provider.generate_structured(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                json_schema=output_type.model_json_schema(),
            )
            try:
                result = output_type.model_validate_json(reply.content)
            except ValidationError as exc:
                # Only the count and schema name: the raw reply may be large or echo user input.
                raise LlmInvalidOutputError(
                    f"{output_type.__name__}: {exc.error_count()} validation error(s)"
                ) from exc
        except LlmError as exc:
            await self._record(purpose, started, reply, _outcome(exc), f"{type(exc).__name__}: {exc}")
            raise
        await self._record(purpose, started, reply, LlmOutcome.OK, None)
        return result

    async def _record(
        self,
        purpose: LlmPurpose,
        started: float,
        reply: LlmReply | None,
        outcome: LlmOutcome,
        error: str | None,
    ) -> None:
        context = observability.current()
        call = LlmCall(
            id=uuid4(),
            at=datetime.now(UTC),
            purpose=purpose,
            model=reply.model if reply else self._provider.model,
            outcome=outcome,
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
            input_tokens=reply.input_tokens if reply else None,
            output_tokens=reply.output_tokens if reply else None,
            error=error,
            request_id=context.get("request_id"),
            review_id=context.get("review_id"),
            stage=context.get("stage"),
        )
        observability.log_event(
            logger,
            "llm.call",
            logging.INFO if outcome is LlmOutcome.OK else logging.WARNING,
            purpose=call.purpose.value,
            model=call.model,
            outcome=call.outcome.value,
            latency_ms=call.latency_ms,
            input_tokens=call.input_tokens,
            output_tokens=call.output_tokens,
            error=call.error,
        )
        try:
            await self._call_log.record(call)
        except Exception:  # telemetry must never fail the request
            logger.exception(
                "could not record LLM call", extra=observability.event_extra("llm.call.record_failed")
            )


def _outcome(exc: LlmError) -> LlmOutcome:
    if isinstance(exc, LlmTransientError):
        return LlmOutcome.TRANSIENT_ERROR
    if isinstance(exc, LlmInvalidOutputError):
        return LlmOutcome.INVALID_OUTPUT
    return LlmOutcome.PERMANENT_ERROR

