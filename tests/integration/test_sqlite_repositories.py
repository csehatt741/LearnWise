import sqlite3
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest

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
from learnwise.infrastructure.sqlite import (
    Database,
    SqlitePromptRepository,
    SqliteReviewRepository,
    SqliteSampleRepository,
)
from learnwise.infrastructure.sqlite.schema import SCHEMA_VERSION

T0 = datetime(2026, 11, 1, 12, 30, 15, 123456, tzinfo=UTC)


class Store:
    """All repositories over one database file; `reopen` simulates a restart."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.db = Database(path)

    async def open(self) -> "Store":
        await self.db.connect()
        self.prompts = SqlitePromptRepository(self.db)
        self.samples = SqliteSampleRepository(self.db)
        self.reviews = SqliteReviewRepository(self.db)
        return self

    async def reopen(self) -> "Store":
        await self.db.close()
        self.db = Database(self.path)
        return await self.open()


@pytest.fixture
async def store(tmp_path: Path) -> AsyncIterator[Store]:
    s = await Store(tmp_path / "learnwise.db").open()
    yield s
    await s.db.close()


def prompt(
    version: int,
    status: PromptStatus = PromptStatus.ACTIVE,
    parent: PromptVersion | None = None,
    review: Review | None = None,
) -> PromptVersion:
    return PromptVersion(
        id=uuid4(),
        version=version,
        instructions=f"instructions v{version}",
        parent_version=parent,
        reason=f"reason v{version}",
        review=review,
        status=status,
        created_at=T0,
    )


def sample(p: PromptVersion, minutes: int = 0, category: Category = Category.OTHER) -> Sample:
    return Sample(
        id=uuid4(),
        input=f"question {uuid4()}",
        output=Classification(category),
        prompt_version=p,
        created_at=T0 + timedelta(minutes=minutes),
    )


def judgment(verdict: Verdict = Verdict.CORRECT) -> Judgment:
    return Judgment(verdict, Classification(Category.MATCH_RESULT), "because")


# --- prompts ----------------------------------------------------------------


async def test_prompt_round_trip_with_parent_and_review(store: Store) -> None:
    review = Review(id=uuid4(), created_at=T0)
    await store.reviews.add(review)
    v1 = prompt(1)
    v2 = prompt(2, PromptStatus.CANDIDATE, parent=v1, review=review)
    await store.prompts.add(v1)
    await store.prompts.add(v2)

    await store.reopen()
    assert await store.prompts.get_active() == v1
    assert await store.prompts.get_by_version(2) == v2
    assert await store.prompts.get_by_review(review.id) == v2
    assert await store.prompts.get_by_version(9) is None
    assert await store.prompts.next_version() == 3


async def test_promote_swaps_active_prompt(store: Store) -> None:
    await store.prompts.add(v1 := prompt(1))
    await store.prompts.add(prompt(2, PromptStatus.CANDIDATE, parent=v1))

    assert await store.prompts.promote(2, expected_active_version=1) is True
    assert (await store.prompts.get_active()).version == 2
    assert (await store.prompts.get_by_version(1)).status is PromptStatus.RETIRED


async def test_promote_refuses_if_active_prompt_changed(store: Store) -> None:
    await store.prompts.add(v1 := prompt(1))
    await store.prompts.add(prompt(2, PromptStatus.CANDIDATE, parent=v1))

    assert await store.prompts.promote(2, expected_active_version=7) is False
    assert (await store.prompts.get_active()).version == 1
    assert (await store.prompts.get_by_version(2)).status is PromptStatus.CANDIDATE


async def test_reject_marks_candidate(store: Store) -> None:
    await store.prompts.add(v1 := prompt(1))
    await store.prompts.add(prompt(2, PromptStatus.CANDIDATE, parent=v1))
    await store.prompts.reject(2)
    assert (await store.prompts.get_by_version(2)).status is PromptStatus.REJECTED


async def test_database_allows_only_one_active_prompt(store: Store) -> None:
    await store.prompts.add(prompt(1))
    with pytest.raises(sqlite3.IntegrityError):
        await store.prompts.add(prompt(2))


# --- samples and idempotency ------------------------------------------------


async def test_sample_round_trip_and_unreviewed_order(store: Store) -> None:
    await store.prompts.add(v1 := prompt(1))
    old, new = sample(v1, minutes=1), sample(v1, minutes=2, category=Category.MATCH_RESULT)
    await store.samples.add(old)
    await store.samples.add(new)

    await store.reopen()
    assert await store.samples.list_unreviewed(10) == [new, old]  # newest first
    assert await store.samples.list_unreviewed(1) == [new]


async def test_samples_in_a_review_are_not_unreviewed(store: Store) -> None:
    await store.prompts.add(v1 := prompt(1))
    a, b = sample(v1, 1), sample(v1, 2)
    await store.samples.add(a)
    await store.samples.add(b)
    review = Review(id=uuid4(), created_at=T0)
    await store.reviews.add(review)
    review.start(1, [a])
    await store.reviews.save(review)

    assert await store.samples.list_unreviewed(10) == [b]


async def test_idempotency_keeps_the_first_sample_for_a_key(store: Store) -> None:
    await store.prompts.add(v1 := prompt(1))
    first, second = sample(v1, 1), sample(v1, 2)

    assert await store.samples.save(first, "k1") == first
    assert await store.samples.save(second, "k1") == first  # second was not stored
    await store.reopen()
    assert await store.samples.find("k1") == first
    assert await store.samples.find("other") is None
    assert await store.samples.list_unreviewed(10) == [first]


# --- reviews ----------------------------------------------------------------


async def judged_review(store: Store, samples: list[Sample], created_at: datetime) -> Review:
    review = Review(id=uuid4(), created_at=created_at)
    await store.reviews.add(review)
    review.start(1, samples)
    for s in samples:
        review.record_judgment(s.id, judgment(Verdict.INCORRECT))
    await store.reviews.save(review)
    return review


async def test_review_round_trip_with_items_and_evaluation(store: Store) -> None:
    await store.prompts.add(v1 := prompt(1))
    earlier_samples = [sample(v1, i) for i in range(3)]
    batch = [sample(v1, 10 + i) for i in range(2)]
    for s in earlier_samples + batch:
        await store.samples.add(s)
    earlier = await judged_review(store, earlier_samples, T0)
    earlier.complete(False, "labels only", T0)
    await store.reviews.save(earlier)

    review = Review(id=uuid4(), created_at=T0 + timedelta(hours=1))
    await store.reviews.add(review)
    review.start(1, batch)
    review.record_judgment(batch[0].id, judgment(Verdict.INCORRECT))
    await store.reviews.save(review)  # checkpoint with one item still pending
    await store.reopen()
    assert await store.reviews.get(review.id) == review

    review.record_judgment(batch[1].id, judgment())
    review.finish_judging()
    await store.prompts.add(prompt(2, PromptStatus.CANDIDATE, parent=v1, review=review))
    review.attach_candidate(2)
    review.record_evaluation(earlier.items, baseline_score=0.5, candidate_score=1.0)
    review.complete(True, "promoted", T0 + timedelta(hours=2))
    await store.reviews.save(review)

    await store.reopen()
    loaded = await store.reviews.get(review.id)
    assert loaded == review
    assert loaded.evaluation_items == earlier.items
    assert await store.reviews.get(uuid4()) is None


async def test_list_unfinished_oldest_first(store: Store) -> None:
    newer = Review(id=uuid4(), created_at=T0 + timedelta(minutes=5))
    older = Review(id=uuid4(), created_at=T0)
    done = Review(id=uuid4(), created_at=T0 - timedelta(days=1))
    done.fail("x", T0)
    for r in (newer, older, done):
        await store.reviews.add(r)
    assert [r.id for r in await store.reviews.list_unfinished()] == [older.id, newer.id]


async def test_list_earlier_items_returns_other_reviews_judged_items(store: Store) -> None:
    await store.prompts.add(v1 := prompt(1))
    old_samples, new_samples, own = [sample(v1, i) for i in (1, 2)], [sample(v1, 3)], [sample(v1, 4)]
    for s in old_samples + new_samples + own:
        await store.samples.add(s)
    old = await judged_review(store, old_samples, T0)
    new = await judged_review(store, new_samples, T0 + timedelta(hours=1))
    current = await judged_review(store, own, T0 + timedelta(hours=2))

    items = await store.reviews.list_earlier_items(current.id, limit=10)
    assert items == [new.items[0], old.items[1], old.items[0]]  # most recent first
    assert await store.reviews.list_earlier_items(current.id, limit=1) == [new.items[0]]


async def test_sample_cannot_join_two_reviews_and_failed_save_changes_nothing(
    store: Store,
) -> None:
    await store.prompts.add(v1 := prompt(1))
    await store.samples.add(s := sample(v1))
    await judged_review(store, [s], T0)

    second = Review(id=uuid4(), created_at=T0)
    await store.reviews.add(second)
    second.start(1, [s])
    with pytest.raises(sqlite3.IntegrityError):
        await store.reviews.save(second)

    stored = await store.reviews.get(second.id)
    assert stored.status is ReviewStatus.QUEUED  # the status update was rolled back too
    assert stored.items == []


async def test_save_unknown_review_fails(store: Store) -> None:
    with pytest.raises(LookupError):
        await store.reviews.save(Review(id=uuid4(), created_at=T0))


async def test_shared_objects_are_loaded_once(store: Store) -> None:
    await store.prompts.add(v1 := prompt(1))
    a, b = sample(v1, 1), sample(v1, 2)
    await store.samples.add(a)
    await store.samples.add(b)
    loaded = await store.samples.list_unreviewed(10)
    assert loaded[0].prompt_version is loaded[1].prompt_version


async def test_review_item_without_judgment_round_trips(store: Store) -> None:
    await store.prompts.add(v1 := prompt(1))
    await store.samples.add(s := sample(v1))
    review = Review(id=uuid4(), created_at=T0)
    await store.reviews.add(review)
    review.start(1, [s])
    await store.reviews.save(review)
    assert (await store.reviews.get(review.id)).items == [ReviewItem(s)]


async def test_prompt_with_review_loads_the_review_state(store: Store) -> None:
    review = Review(id=uuid4(), created_at=T0)
    await store.reviews.add(review)
    await store.prompts.add(v1 := prompt(1))
    await store.prompts.add(prompt(2, PromptStatus.CANDIDATE, parent=v1, review=review))

    review.fail("boom", T0)
    await store.reviews.save(review)
    candidate = await store.prompts.get_by_version(2)
    assert candidate.review == replace(review)  # current state, not a stale copy


async def test_v1_database_is_upgraded_with_review_stages(store: Store) -> None:
    """A database created before reviews had stages gets the column, derived from status."""
    queued, running, done = (Review(id=uuid4(), created_at=T0) for _ in range(3))
    running.start(1, [])
    done.fail("x", T0)
    for r in (queued, running, done):
        await store.reviews.add(r)
    async with store.db.transaction() as conn:  # turn it back into a v1 database
        await conn.execute("DROP INDEX reviews_unfinished")
        await conn.execute("ALTER TABLE reviews DROP COLUMN stage")
        await conn.execute("CREATE INDEX reviews_unfinished ON reviews (created_at) "
                           "WHERE status IN ('queued', 'running')")
        await conn.execute("PRAGMA user_version = 1")

    await store.reopen()
    assert (await store.reviews.get(queued.id)).stage is ReviewStage.START
    assert (await store.reviews.get(running.id)).stage is ReviewStage.JUDGE
    assert (await store.reviews.get(done.id)).stage is ReviewStage.DONE
    async with store.db.read() as conn:
        async with conn.execute("PRAGMA user_version") as c:
            assert (await c.fetchone())[0] == SCHEMA_VERSION
        async with conn.execute("SELECT name FROM sqlite_master WHERE name = 'llm_calls'") as c:
            assert await c.fetchone() is not None  # later upgrades were applied too
