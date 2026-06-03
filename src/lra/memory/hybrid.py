"""Hybrid retrieval: BM25 (lexical) + dense (semantic) fused with Reciprocal Rank Fusion.

Lexical and dense retrieval catch different things; RRF fuses their rankings robustly without
score calibration. This is the standard two-stage recipe (fuse, then optionally cross-encoder
rerank). All pure-Python so it runs at $0 and is deterministic.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from lra.contracts.memory import MemoryRecord, RetrievalHit, SemanticIndex

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Index:
    """A minimal in-memory BM25 keyword index."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b
        self._ids: list[str] = []
        self._tokens: list[list[str]] = []

    def add(self, records: list[MemoryRecord]) -> None:
        for record in records:
            self._ids.append(record.id)
            self._tokens.append(_tokenize(record.text))

    def query(self, text: str, *, k: int = 10) -> list[tuple[str, float]]:
        if not self._ids:
            return []
        n = len(self._ids)
        avgdl = sum(len(toks) for toks in self._tokens) / n
        q_terms = set(_tokenize(text))
        df: Counter[str] = Counter()
        for toks in self._tokens:
            for term in set(toks) & q_terms:
                df[term] += 1

        scored: list[tuple[str, float]] = []
        for doc_id, toks in zip(self._ids, self._tokens, strict=True):
            tf = Counter(toks)
            dl = len(toks)
            score = 0.0
            for term in q_terms:
                if df[term] == 0:
                    continue
                idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                freq = tf[term]
                denom = freq + self._k1 * (1 - self._b + self._b * dl / avgdl)
                score += idf * (freq * (self._k1 + 1)) / denom if denom else 0.0
            if score > 0:
                scored.append((doc_id, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]


def reciprocal_rank_fusion(rankings: list[list[str]], *, k: int = 60) -> list[tuple[str, float]]:
    """Fuse ranked id-lists via RRF: score = sum 1/(k + rank)."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda pair: pair[1], reverse=True)


class HybridRetriever:
    """Combines a dense ``SemanticIndex`` and a ``BM25Index`` via RRF."""

    def __init__(self, *, semantic: SemanticIndex, bm25: BM25Index | None = None) -> None:
        self._semantic = semantic
        self._bm25 = bm25 or BM25Index()
        self._records: dict[str, MemoryRecord] = {}

    async def add(self, records: list[MemoryRecord]) -> None:
        for record in records:
            self._records[record.id] = record
        self._bm25.add(records)
        await self._semantic.add(records)

    async def query(self, text: str, *, k: int = 5, candidate_k: int = 20) -> list[RetrievalHit]:
        dense = [hit.record.id for hit in await self._semantic.query(text, k=candidate_k)]
        lexical = [doc_id for doc_id, _ in self._bm25.query(text, k=candidate_k)]
        fused = reciprocal_rank_fusion([dense, lexical])
        hits: list[RetrievalHit] = []
        for doc_id, score in fused:
            record = self._records.get(doc_id)
            if record is not None:
                hits.append(RetrievalHit(record=record, score=score))
            if len(hits) >= k:
                break
        return hits
