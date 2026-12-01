import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import aiosqlite

from learnwise.infrastructure.sqlite.schema import MIGRATIONS, SCHEMA, SCHEMA_VERSION


class Database:
    """One SQLite connection shared by all repositories.

    Access goes through `read()` or `transaction()`, which hold a lock: all
    coroutines share the connection, so without it one coroutine's statements
    could end up inside another's transaction. SQLite allows one writer at a
    time anyway, so this costs little at this scale.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = str(path)
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        # isolation_level=None: no implicit transactions; we BEGIN/COMMIT explicitly.
        conn = await aiosqlite.connect(self._path, isolation_level=None)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA foreign_keys = ON")
        await conn.execute("PRAGMA busy_timeout = 5000")
        if self._path != ":memory:":
            # WAL: a crash never leaves a half-written transaction behind.
            await conn.execute("PRAGMA journal_mode = WAL")
            await conn.execute("PRAGMA synchronous = NORMAL")
        self._conn = conn
        await self._migrate()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @asynccontextmanager
    async def read(self) -> AsyncGenerator[aiosqlite.Connection, None]:
        async with self._lock:
            yield self._connection()

    @asynccontextmanager
    async def transaction(self) -> AsyncGenerator[aiosqlite.Connection, None]:
        """Run the block in one write transaction: all of it commits, or none."""
        async with self._lock:
            conn = self._connection()
            await conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                await conn.rollback()
                raise
            await conn.commit()

    async def _migrate(self) -> None:
        async with self.transaction() as conn:
            async with conn.execute("PRAGMA user_version") as cursor:
                row = await cursor.fetchone()
            current = row[0] if row else 0
            if current > SCHEMA_VERSION:
                raise RuntimeError(
                    f"database schema v{current} is newer than this code (v{SCHEMA_VERSION})"
                )
            if current == 0:  # fresh database: create the latest schema
                statements = [s for s in SCHEMA.split(";") if s.strip()]
            else:  # older database: apply the upgrades it is missing
                statements = [
                    s for version in range(current + 1, SCHEMA_VERSION + 1) for s in MIGRATIONS[version]
                ]
            for statement in statements:
                await conn.execute(statement)
            await conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def _connection(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("database is not connected")
        return self._conn
