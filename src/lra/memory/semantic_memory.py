"""An in-memory semantic index (cosine similarity).

The $0/offline default and the reference implementation of the ``SemanticIndex`` contract. The
pgvector-backed store (added with the Postgres infra) implements the same interface, so callers
never change. Records are stamped with the embedder's model+version on insert, and queries only
compare within a single (model, version) — never across — to avoid silent vector drift.
"""

from __future__ import annotations

import math

from lra.contracts.memory import Embedder, MemoryRecord, RetrievalHit, SemanticIndex


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two equal-length vectors (0.0 if either is degenerate)."""
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class InMemorySemanticIndex(SemanticIndex):
    """A simple, exact-cosine semantic index backed by Python lists."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self._records: list[MemoryRecord] = []
        self._vectors: list[list[float]] = []

    async def add(self, records: list[MemoryRecord]) -> None:
        if not records:
            return
        vectors = await self._embedder.embed([r.text for r in records])
        for record, vector in zip(records, vectors, strict=True):
            stamped = record.model_copy(
                update={
                    "embedding_model": self._embedder.name,
                    "embedding_version": self._embedder.version,
                }
            )
            self._records.append(stamped)
            self._vectors.append(vector)

    async def query(self, text: str, *, k: int = 5) -> list[RetrievalHit]:
        if not self._records:
            return []
        query_vec = (await self._embedder.embed([text]))[0]
        scored = [
            RetrievalHit(record=record, score=cosine(query_vec, vector))
            for record, vector in zip(self._records, self._vectors, strict=True)
            if record.valid
            and record.embedding_model == self._embedder.name
            and record.embedding_version == self._embedder.version
        ]
        scored.sort(key=lambda hit: hit.score, reverse=True)
        return scored[:k]

    def __len__(self) -> int:
        return len(self._records)
