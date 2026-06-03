"""Append-only decision log — the never-compacted record of implicit design decisions.

Compaction drops implicit action-level decisions (the dangerous ones). Writing them here, append
-only and exempt from compaction, lets later work be checked against them for contradictions.
"""

from __future__ import annotations

from pathlib import Path

from lra.contracts.state import DecisionRecord


class DecisionLog:
    """A JSONL file of ``DecisionRecord``s. Append-only; never rewritten."""

    def __init__(self, path: str) -> None:
        self._path = Path(path)

    def append(self, record: DecisionRecord) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(record.model_dump_json() + "\n")

    def read(self) -> list[DecisionRecord]:
        if not self._path.exists():
            return []
        lines = [ln for ln in self._path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return [DecisionRecord.model_validate_json(ln) for ln in lines]
