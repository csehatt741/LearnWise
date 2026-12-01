from uuid import UUID

from learnwise.domain import PromptStatus, PromptVersion
from learnwise.infrastructure.sqlite.database import Database
from learnwise.infrastructure.sqlite.mapping import Loader, to_text


class SqlitePromptRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def get_active(self) -> PromptVersion | None:
        return await self._find("SELECT id FROM prompt_versions WHERE status = 'active'")

    async def get_by_version(self, version: int) -> PromptVersion | None:
        return await self._find("SELECT id FROM prompt_versions WHERE version = ?", version)

    async def get_by_review(self, review_id: UUID) -> PromptVersion | None:
        return await self._find(
            "SELECT id FROM prompt_versions WHERE review_id = ?", str(review_id)
        )

    async def next_version(self) -> int:
        async with self._db.read() as conn:
            async with conn.execute("SELECT COALESCE(MAX(version), 0) + 1 FROM prompt_versions") as c:
                row = await c.fetchone()
        assert row is not None
        return int(row[0])

    async def add(self, prompt: PromptVersion) -> None:
        async with self._db.transaction() as conn:
            await conn.execute(
                """INSERT INTO prompt_versions
                   (id, version, instructions, parent_id, reason, review_id, status, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    str(prompt.id),
                    prompt.version,
                    prompt.instructions,
                    str(prompt.parent_version.id) if prompt.parent_version else None,
                    prompt.reason,
                    str(prompt.review.id) if prompt.review else None,
                    prompt.status.value,
                    to_text(prompt.created_at),
                ),
            )

    async def promote(self, candidate_version: int, expected_active_version: int) -> bool:
        async with self._db.transaction() as conn:
            async with conn.execute(
                "SELECT version FROM prompt_versions WHERE status = 'active'"
            ) as c:
                active = await c.fetchone()
            if active is None or active["version"] != expected_active_version:
                return False
            # Retire first: the unique index allows only one active row at a time.
            await conn.execute(
                "UPDATE prompt_versions SET status = ? WHERE version = ?",
                (PromptStatus.RETIRED.value, expected_active_version),
            )
            cursor = await conn.execute(
                "UPDATE prompt_versions SET status = ? WHERE version = ? AND status = ?",
                (PromptStatus.ACTIVE.value, candidate_version, PromptStatus.CANDIDATE.value),
            )
            if cursor.rowcount != 1:
                raise LookupError(f"prompt version {candidate_version} is not a candidate")
            return True

    async def reject(self, version: int) -> None:
        async with self._db.transaction() as conn:
            await conn.execute(
                "UPDATE prompt_versions SET status = ? WHERE version = ? AND status = ?",
                (PromptStatus.REJECTED.value, version, PromptStatus.CANDIDATE.value),
            )

    async def _find(self, sql: str, *params: object) -> PromptVersion | None:
        async with self._db.read() as conn:
            async with conn.execute(sql, params) as c:
                row = await c.fetchone()
            return await Loader(conn).prompt(row["id"]) if row else None
