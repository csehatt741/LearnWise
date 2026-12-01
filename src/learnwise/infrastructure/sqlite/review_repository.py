from uuid import UUID

import aiosqlite

from learnwise.domain import Review, ReviewItem
from learnwise.infrastructure.sqlite.database import Database
from learnwise.infrastructure.sqlite.mapping import Loader, to_text


class SqliteReviewRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def add(self, review: Review) -> None:
        async with self._db.transaction() as conn:
            await conn.execute(
                "INSERT INTO reviews (id, created_at, status) VALUES (?, ?, ?)",
                (str(review.id), to_text(review.created_at), review.status.value),
            )
            await _write(conn, review)

    async def save(self, review: Review) -> None:
        """Write the review and its items in one transaction, so a crash
        leaves either the previous checkpoint or this one, never a mix."""
        async with self._db.transaction() as conn:
            await _write(conn, review)

    async def get(self, review_id: UUID) -> Review | None:
        async with self._db.read() as conn:
            async with conn.execute("SELECT id FROM reviews WHERE id = ?", (str(review_id),)) as c:
                row = await c.fetchone()
            return await Loader(conn).review(row["id"]) if row else None

    async def list_unfinished(self) -> list[Review]:
        async with self._db.read() as conn:
            async with conn.execute(
                """SELECT id FROM reviews WHERE status IN ('queued', 'running')
                   ORDER BY created_at"""
            ) as c:
                rows = await c.fetchall()
            loader = Loader(conn)
            return [await loader.review(row["id"]) for row in rows]

    async def list_earlier_items(self, exclude_review_id: UUID, limit: int) -> list[ReviewItem]:
        async with self._db.read() as conn:
            async with conn.execute(
                """SELECT ri.* FROM review_items ri
                   JOIN reviews r ON r.id = ri.review_id
                   WHERE ri.review_id != ? AND ri.verdict IS NOT NULL
                   ORDER BY r.created_at DESC, ri.position DESC
                   LIMIT ?""",
                (str(exclude_review_id), limit),
            ) as c:
                rows = await c.fetchall()
            loader = Loader(conn)
            return [await loader.item(row) for row in rows]


async def _write(conn: aiosqlite.Connection, review: Review) -> None:
    review_id = str(review.id)
    cursor = await conn.execute(
        """UPDATE reviews SET status = ?, stage = ?, attempts = ?, baseline_version = ?,
               candidate_version = ?, baseline_score = ?, candidate_score = ?,
               promoted = ?, reason = ?, error = ?, finished_at = ?
           WHERE id = ?""",
        (
            review.status.value,
            review.stage.value,
            review.attempts,
            review.baseline_version,
            review.candidate_version,
            review.baseline_score,
            review.candidate_score,
            None if review.promoted is None else int(review.promoted),
            review.reason,
            review.error,
            to_text(review.finished_at) if review.finished_at else None,
            review_id,
        ),
    )
    if cursor.rowcount != 1:
        raise LookupError(f"review {review_id} does not exist")

    # Items only gain judgments after start, so an upsert per item is enough.
    # A sample already in another review violates the UNIQUE(sample_id) constraint.
    await conn.executemany(
        """INSERT INTO review_items
               (review_id, sample_id, position, verdict, expected_category, rationale)
           VALUES (?, ?, ?, ?, ?, ?)
           ON CONFLICT (review_id, sample_id) DO UPDATE SET
               position = excluded.position,
               verdict = excluded.verdict,
               expected_category = excluded.expected_category,
               rationale = excluded.rationale""",
        [
            (
                review_id,
                str(item.sample.id),
                position,
                item.judgment.verdict.value if item.judgment else None,
                item.judgment.expected.category.value if item.judgment else None,
                item.judgment.rationale if item.judgment else None,
            )
            for position, item in enumerate(review.items)
        ],
    )

    await conn.execute("DELETE FROM review_evaluation_items WHERE review_id = ?", (review_id,))
    await conn.executemany(
        "INSERT INTO review_evaluation_items (review_id, sample_id, position) VALUES (?, ?, ?)",
        [
            (review_id, str(item.sample.id), position)
            for position, item in enumerate(review.evaluation_items)
        ],
    )
