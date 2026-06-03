"""Postgres + pgvector semantic store (production implementation of ``SemanticIndex``).

Same interface as the in-memory index, so callers never change. Requires the ``postgres`` extra
(``psycopg`` + ``pgvector``) and the schema in ``db/migrations/0001_init.sql``. Queries are gated
by (embedding_model, embedding_version) so vectors are never compared across embedder versions.
Imported only when ``LRA_MODEL_BACKEND``-adjacent config selects Postgres — not at package import.
"""

from __future__ import annotations

import uuid
from typing import Any

from pgvector.psycopg import register_vector_async
from psycopg_pool import AsyncConnectionPool

from lra.contracts.memory import Embedder, MemoryRecord, RetrievalHit


class PgSemanticIndex:
    """A ``SemanticIndex`` backed by Postgres + pgvector (HNSW cosine)."""

    def __init__(self, *, dsn: str, embedder: Embedder) -> None:
        self._dsn = dsn
        self._embedder = embedder
        self._pool: AsyncConnectionPool | None = None

    async def _ensure_pool(self) -> AsyncConnectionPool:
        if self._pool is None:
            pool = AsyncConnectionPool(self._dsn, open=False, configure=_register_vector)
            await pool.open()
            self._pool = pool
        return self._pool

    async def add(self, records: list[MemoryRecord]) -> None:
        if not records:
            return
        vectors = await self._embedder.embed([r.text for r in records])
        pool = await self._ensure_pool()
        async with pool.connection() as conn:
            for record, vector in zip(records, vectors, strict=True):
                await conn.execute(
                    "INSERT INTO semantic_memory "
                    "(id, mission_id, text, embedding, embedding_model, embedding_version, valid) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    (
                        str(uuid.uuid4()),
                        record.metadata.get("mission_id"),
                        record.text,
                        vector,
                        self._embedder.name,
                        self._embedder.version,
                        record.valid,
                    ),
                )

    async def query(self, text: str, *, k: int = 5) -> list[RetrievalHit]:
        query_vec = (await self._embedder.embed([text]))[0]
        pool = await self._ensure_pool()
        async with pool.connection() as conn:
            cursor = await conn.execute(
                "SELECT id, text, embedding_model, embedding_version, valid, "
                "1 - (embedding <=> %s) AS score "
                "FROM semantic_memory "
                "WHERE valid AND embedding_model = %s AND embedding_version = %s "
                "ORDER BY embedding <=> %s LIMIT %s",
                (
                    query_vec,
                    self._embedder.name,
                    self._embedder.version,
                    query_vec,
                    k,
                ),
            )
            rows = await cursor.fetchall()

        hits: list[RetrievalHit] = []
        for row in rows:
            record = MemoryRecord(
                id=str(row[0]),
                kind="semantic",
                text=str(row[1]),
                embedding_model=str(row[2]),
                embedding_version=str(row[3]),
                valid=bool(row[4]),
            )
            hits.append(RetrievalHit(record=record, score=float(row[5])))
        return hits

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None


async def _register_vector(conn: Any) -> None:
    await register_vector_async(conn)
