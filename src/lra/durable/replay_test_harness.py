"""Worker-versioning safety net: replay recorded histories against the current workflow code.

Run in CI on every PR. If a code change would break the deterministic replay of a real recorded
history, replay fails here — *before* a deploy can corrupt a weeks-long in-flight mission. This is
the determinism guarantee that makes mid-run deploys safe (paired with pinned Build IDs).
"""

from __future__ import annotations

from pathlib import Path

from temporalio.client import WorkflowHistory
from temporalio.worker import Replayer

from lra.durable.workflows import MissionWorkflow


async def replay_histories(history_dir: str) -> int:
    """Replay every ``*.json`` history in ``history_dir``; raise on the first replay failure.

    Returns the number of histories successfully replayed.
    """
    replayer = Replayer(workflows=[MissionWorkflow])
    count = 0
    for path in sorted(Path(history_dir).glob("*.json")):
        history = WorkflowHistory.from_json(path.stem, path.read_text(encoding="utf-8"))
        await replayer.replay_workflow(history)
        count += 1
    return count
