"""Sleep-time memory consolidation: episodes → durable semantic facts.

Runs in the background (e.g. during a durable-sleep window). Uses the model to distill recent
episodes into reusable facts, with a deterministic fallback so it never fails. Forgetting is
conservative: ``soft_invalidate`` flips ``valid=False`` (never an in-place LLM rewrite of a fact,
which would risk turning a hallucination into 'remembered truth').
"""

from __future__ import annotations

import json
from collections.abc import Callable

from lra.contracts.memory import MemoryRecord
from lra.contracts.model import ModelMessage, ModelProvider
from lra.ids import new_id

_INSTRUCTIONS = (
    "Distill the episodes below into a short list of durable, reusable FACTS about the "
    "repository/domain (each a single sentence). Reply with ONLY a JSON array of strings."
)


def _parse_facts(text: str) -> list[str]:
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
        except ValueError:
            parsed = None
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    return []


async def consolidate(
    *, model: ModelProvider, episodes: list[str], mission_id: str | None = None
) -> list[MemoryRecord]:
    """Distill ``episodes`` into semantic ``MemoryRecord`` facts (model-driven, safe fallback)."""
    if not episodes:
        return []
    joined = "\n".join(f"- {episode}" for episode in episodes[-200:])
    result = await model.complete(
        [
            ModelMessage(role="system", content="You are the Librarian; consolidate memory."),
            ModelMessage(role="user", content=f"{_INSTRUCTIONS}\n\nEpisodes:\n{joined}"),
        ]
    )
    facts = _parse_facts(result.text)
    if not facts:
        # Deterministic fallback: keep the most recent distinct episodes as facts.
        facts = list(dict.fromkeys(episodes))[-10:]
    metadata = {"mission_id": mission_id} if mission_id else {}
    return [
        MemoryRecord(id=new_id("fact"), kind="semantic", text=fact, metadata=metadata)
        for fact in facts
    ]


def soft_invalidate(
    records: list[MemoryRecord], *, predicate: Callable[[MemoryRecord], bool]
) -> int:
    """Soft-forget: mark matching records invalid (never deletes; never rewrites). Returns count."""
    count = 0
    for record in records:
        if record.valid and predicate(record):
            record.valid = False
            count += 1
    return count
