"""Postgres repositories (requires the ``postgres`` extra).

Persist mission state + the cost ledger to the tables in ``db/migrations/0001_init.sql`` so a
mission's status/spend is queryable with plain SQL and survives independently of git. Imported
only when Postgres is configured — not at package import.
"""

from __future__ import annotations

import psycopg

from lra.governor.cost import CostEntry


class CostLedgerRepo:
    """Persists per-turn spend to ``cost_ledger``."""

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    async def record(self, mission_id: str, entry: CostEntry) -> None:
        async with await psycopg.AsyncConnection.connect(self._dsn, autocommit=True) as conn:
            await conn.execute(
                "INSERT INTO cost_ledger "
                "(mission_id, cycle_id, model, input_tokens, output_tokens, usd) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                (
                    mission_id,
                    entry.cycle_id,
                    entry.model,
                    entry.input_tokens,
                    entry.output_tokens,
                    entry.usd,
                ),
            )

    async def total_usd(self, mission_id: str) -> float:
        async with await psycopg.AsyncConnection.connect(self._dsn, autocommit=True) as conn:
            cursor = await conn.execute(
                "SELECT COALESCE(SUM(usd), 0) FROM cost_ledger WHERE mission_id = %s",
                (mission_id,),
            )
            row = await cursor.fetchone()
            return float(row[0]) if row else 0.0


class MissionRepo:
    """Upserts/reads mission rows (status, head_sha) in ``missions``."""

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    async def upsert(
        self, *, mission_id: str, title: str, status: str, head_sha: str | None = None
    ) -> None:
        async with await psycopg.AsyncConnection.connect(self._dsn, autocommit=True) as conn:
            await conn.execute(
                "INSERT INTO missions (mission_id, title, status, head_sha) "
                "VALUES (%s, %s, %s, %s) "
                "ON CONFLICT (mission_id) DO UPDATE SET "
                "status = EXCLUDED.status, head_sha = EXCLUDED.head_sha, updated_at = now()",
                (mission_id, title, status, head_sha),
            )

    async def get_status(self, mission_id: str) -> str | None:
        async with await psycopg.AsyncConnection.connect(self._dsn, autocommit=True) as conn:
            cursor = await conn.execute(
                "SELECT status FROM missions WHERE mission_id = %s", (mission_id,)
            )
            row = await cursor.fetchone()
            return str(row[0]) if row else None
