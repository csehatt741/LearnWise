from datetime import datetime
from uuid import UUID

import aiosqlite

from learnwise.application.clients.llm import LlmCall, LlmOutcome, LlmPurpose
from learnwise.infrastructure.sqlite.database import Database
from learnwise.infrastructure.sqlite.mapping import to_text


class SqliteLlmCallLog:
    """The `llm_calls` table: one row per LLM call attempt."""

    def __init__(self, db: Database) -> None:
        self._db = db

    async def record(self, call: LlmCall) -> None:
        async with self._db.transaction() as conn:
            await conn.execute(
                """INSERT INTO llm_calls
                   (id, at, purpose, model, outcome, latency_ms, input_tokens, output_tokens,
                    error, request_id, review_id, stage)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    str(call.id),
                    to_text(call.at),
                    call.purpose.value,
                    call.model,
                    call.outcome.value,
                    call.latency_ms,
                    call.input_tokens,
                    call.output_tokens,
                    call.error,
                    call.request_id,
                    call.review_id,
                    call.stage,
                ),
            )

    async def for_review(self, review_id: UUID) -> list[LlmCall]:
        return await self._select("WHERE review_id = ?", str(review_id))

    async def for_request(self, request_id: str) -> list[LlmCall]:
        return await self._select("WHERE request_id = ?", request_id)

    async def since(self, at: datetime) -> list[LlmCall]:
        return await self._select("WHERE at >= ?", to_text(at))

    async def _select(self, where: str, param: str) -> list[LlmCall]:
        async with self._db.read() as conn:
            async with conn.execute(
                f"SELECT * FROM llm_calls {where} ORDER BY at, rowid", (param,)
            ) as cursor:
                return [_call(row) for row in await cursor.fetchall()]


def _call(row: aiosqlite.Row) -> LlmCall:
    return LlmCall(
        id=UUID(row["id"]),
        at=datetime.fromisoformat(row["at"]),
        purpose=LlmPurpose(row["purpose"]),
        model=row["model"],
        outcome=LlmOutcome(row["outcome"]),
        latency_ms=row["latency_ms"],
        input_tokens=row["input_tokens"],
        output_tokens=row["output_tokens"],
        error=row["error"],
        request_id=row["request_id"],
        review_id=row["review_id"],
        stage=row["stage"],
    )
