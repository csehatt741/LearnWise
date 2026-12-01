from learnwise.domain import Sample
from learnwise.infrastructure.sqlite.database import Database
from learnwise.infrastructure.sqlite.mapping import Loader, to_text

_INSERT = """INSERT INTO samples
    (id, input, category, prompt_version_id, idempotency_key, created_at)
    VALUES (?, ?, ?, ?, ?, ?)"""


class SqliteSampleRepository:
    """Stores samples in the `samples` table.

    Keyed samples are ordinary rows with an `idempotency_key`; the column's
    UNIQUE constraint makes "store unless the key is taken" a single atomic insert.
    """

    def __init__(self, db: Database) -> None:
        self._db = db

    async def add(self, sample: Sample) -> None:
        async with self._db.transaction() as conn:
            await conn.execute(_INSERT, _params(sample, None))

    async def list_unreviewed(self, limit: int) -> list[Sample]:
        async with self._db.read() as conn:
            async with conn.execute(
                """SELECT s.id FROM samples s
                   LEFT JOIN review_items ri ON ri.sample_id = s.id
                   WHERE ri.sample_id IS NULL
                   ORDER BY s.created_at DESC
                   LIMIT ?""",
                (limit,),
            ) as cursor:
                rows = await cursor.fetchall()
            loader = Loader(conn)
            return [await loader.sample(row["id"]) for row in rows]

    async def find(self, idempotency_key: str) -> Sample | None:
        async with self._db.read() as conn:
            async with conn.execute(
                "SELECT id FROM samples WHERE idempotency_key = ?", (idempotency_key,)
            ) as cursor:
                row = await cursor.fetchone()
            return await Loader(conn).sample(row["id"]) if row else None

    async def save(self, sample: Sample, idempotency_key: str) -> Sample:
        async with self._db.transaction() as conn:
            await conn.execute(
                _INSERT + " ON CONFLICT (idempotency_key) DO NOTHING",
                _params(sample, idempotency_key),
            )
            async with conn.execute(
                "SELECT id FROM samples WHERE idempotency_key = ?", (idempotency_key,)
            ) as cursor:
                row = await cursor.fetchone()
            assert row is not None
            if row["id"] == str(sample.id):
                return sample
            return await Loader(conn).sample(row["id"])  # stored earlier under this key


def _params(sample: Sample, idempotency_key: str | None) -> tuple[object, ...]:
    return (
        str(sample.id),
        sample.input,
        sample.output.category.value,
        str(sample.prompt_version.id),
        idempotency_key,
        to_text(sample.created_at),
    )
