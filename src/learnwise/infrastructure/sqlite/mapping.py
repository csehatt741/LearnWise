"""Conversions between rows and domain objects.

Rows reference each other by id; `Loader` rebuilds the object graph the domain
expects (a sample holds its prompt version, a prompt version its parent and its
review, a review its items' samples). One loader is used per repository call:
it builds each object once, so shared objects are not loaded twice.
"""

from datetime import UTC, datetime
from uuid import UUID

import aiosqlite

from learnwise.domain import (
    Category,
    Classification,
    Judgment,
    PromptStatus,
    PromptVersion,
    Review,
    ReviewItem,
    ReviewStage,
    ReviewStatus,
    Sample,
    Verdict,
)


def to_text(value: datetime) -> str:
    """UTC, fixed width: text order is time order, so SQL can sort on it."""
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def to_datetime(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value is not None else None


def to_bool(value: int | None) -> bool | None:
    return bool(value) if value is not None else None


class Loader:
    def __init__(self, conn: aiosqlite.Connection) -> None:
        self._conn = conn
        self._prompts: dict[str, PromptVersion] = {}
        self._samples: dict[str, Sample] = {}
        self._reviews: dict[str, Review] = {}
        self._loading: set[str] = set()

    async def prompt(self, prompt_id: str) -> PromptVersion:
        if prompt_id in self._prompts:
            return self._prompts[prompt_id]
        row = await self._one("SELECT * FROM prompt_versions WHERE id = ?", prompt_id)
        with self._guard(prompt_id):
            parent = await self.prompt(row["parent_id"]) if row["parent_id"] else None
            review = await self.review(row["review_id"]) if row["review_id"] else None
        prompt = PromptVersion(
            id=UUID(row["id"]),
            version=row["version"],
            instructions=row["instructions"],
            parent_version=parent,
            reason=row["reason"],
            review=review,
            status=PromptStatus(row["status"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )
        self._prompts[prompt_id] = prompt
        return prompt

    async def sample(self, sample_id: str) -> Sample:
        if sample_id in self._samples:
            return self._samples[sample_id]
        row = await self._one("SELECT * FROM samples WHERE id = ?", sample_id)
        with self._guard(sample_id):
            prompt = await self.prompt(row["prompt_version_id"])
        sample = Sample(
            id=UUID(row["id"]),
            input=row["input"],
            output=Classification(Category(row["category"])),
            prompt_version=prompt,
            created_at=datetime.fromisoformat(row["created_at"]),
        )
        self._samples[sample_id] = sample
        return sample

    async def review(self, review_id: str) -> Review:
        if review_id in self._reviews:
            return self._reviews[review_id]
        row = await self._one("SELECT * FROM reviews WHERE id = ?", review_id)
        with self._guard(review_id):
            items = [
                await self.item(r)
                for r in await self._all(
                    "SELECT * FROM review_items WHERE review_id = ? ORDER BY position", review_id
                )
            ]
            evaluation_items = [
                await self.item(r)
                for r in await self._all(
                    """SELECT ri.* FROM review_evaluation_items e
                       JOIN review_items ri ON ri.sample_id = e.sample_id
                       WHERE e.review_id = ? ORDER BY e.position""",
                    review_id,
                )
            ]
        review = Review(
            id=UUID(row["id"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            status=ReviewStatus(row["status"]),
            stage=ReviewStage(row["stage"]),
            attempts=row["attempts"],
            baseline_version=row["baseline_version"],
            items=items,
            candidate_version=row["candidate_version"],
            evaluation_items=evaluation_items,
            baseline_score=row["baseline_score"],
            candidate_score=row["candidate_score"],
            promoted=to_bool(row["promoted"]),
            reason=row["reason"],
            error=row["error"],
            finished_at=to_datetime(row["finished_at"]),
        )
        self._reviews[review_id] = review
        return review

    async def item(self, row: aiosqlite.Row) -> ReviewItem:
        judgment = None
        if row["verdict"] is not None:
            judgment = Judgment(
                verdict=Verdict(row["verdict"]),
                expected=Classification(Category(row["expected_category"])),
                rationale=row["rationale"],
            )
        return ReviewItem(sample=await self.sample(row["sample_id"]), judgment=judgment)

    async def _one(self, sql: str, *params: object) -> aiosqlite.Row:
        async with self._conn.execute(sql, params) as cursor:
            row = await cursor.fetchone()
        if row is None:
            raise LookupError(f"no row for {sql!r} {params}")
        return row

    async def _all(self, sql: str, *params: object) -> list[aiosqlite.Row]:
        async with self._conn.execute(sql, params) as cursor:
            return list(await cursor.fetchall())

    def _guard(self, key: str) -> "_Guard":
        return _Guard(self._loading, key)


class _Guard:
    """Detects reference cycles in the data, which would otherwise recurse forever."""

    def __init__(self, loading: set[str], key: str) -> None:
        self._loading = loading
        self._key = key

    def __enter__(self) -> None:
        if self._key in self._loading:
            raise RuntimeError(f"reference cycle while loading {self._key}")
        self._loading.add(self._key)

    def __exit__(self, *exc: object) -> None:
        self._loading.discard(self._key)
