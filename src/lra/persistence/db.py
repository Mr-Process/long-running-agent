"""Apply SQL migrations to the app Postgres (requires the ``postgres`` extra).

Reads ``db/migrations/*.sql`` in order and executes each statement. Idempotent because the schema
uses ``CREATE TABLE IF NOT EXISTS`` / ``ON CONFLICT DO NOTHING``.
"""

from __future__ import annotations

from pathlib import Path

import psycopg


async def apply_migrations(dsn: str, *, migrations_dir: str = "db/migrations") -> int:
    """Execute every ``*.sql`` migration in ``migrations_dir`` against ``dsn``; return the count."""
    files = sorted(Path(migrations_dir).glob("*.sql"))
    async with await psycopg.AsyncConnection.connect(dsn, autocommit=True) as conn:
        for path in files:
            sql = path.read_text(encoding="utf-8")
            for statement in (s.strip() for s in sql.split(";")):
                if statement:
                    await conn.execute(statement)
    return len(files)
