"""In-session context compaction.

When a multi-turn cycle's message list grows, summarize the older turns into one compact,
state-carrying note (task / decisions / discoveries incl. failed approaches / next steps),
keeping the system message and the most recent turns verbatim. This holds long sessions inside the
context window without losing load-bearing facts.
"""

from __future__ import annotations

from lra.contracts.model import ModelMessage, ModelProvider

_SUMMARY_INSTRUCTIONS = (
    "Summarize the conversation so far into a compact, state-carrying note. Preserve: the task, "
    "key decisions (and why), discoveries INCLUDING failed approaches, and next steps. Be terse."
)


async def compact_messages(
    *, model: ModelProvider, messages: list[ModelMessage], keep_last: int = 4
) -> list[ModelMessage]:
    """Return a compacted message list (system + summary-of-older + last ``keep_last`` turns)."""
    system = [m for m in messages if m.role == "system"][:1]
    body = [m for m in messages if m.role != "system"]
    if len(body) <= keep_last:
        return messages

    to_summarize = body[:-keep_last]
    recent = body[-keep_last:]
    transcript = "\n".join(f"{m.role}: {m.content}" for m in to_summarize)[:12000]
    result = await model.complete(
        [
            ModelMessage(role="system", content=_SUMMARY_INSTRUCTIONS),
            ModelMessage(role="user", content=transcript),
        ]
    )
    summary = ModelMessage(
        role="user", content=f"[compacted summary of earlier turns]\n{result.text[:4000]}"
    )
    return [*system, summary, *recent]
