"""``GitMissionAnchor`` — the durable source of truth, implemented on git.

Anchor files live under ``.lra/`` inside the target repo and are committed alongside the agent's
code changes, so every checkpoint is one atomic commit capturing *both* the work and the
progress. ``read_situational_awareness`` reconstructs the full picture from these files + git log
in milliseconds, which is what lets any crash/reboot/compaction resume coherently.

Layout (inside the worked repo):
    .lra/checklist.json     — the machine-readable Checklist
    .lra/progress.md        — human-readable progress narrative
    .lra/decisions.ndjson   — append-only DecisionRecord log (never compacted)
    .lra/events.ndjson      — append-only EventRecord (episodic) log
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from lra.contracts.state import (
    Checklist,
    Checkpoint,
    DecisionRecord,
    EventRecord,
    SituationSnapshot,
)
from lra.state import git_ops

ANCHOR_DIR = ".lra"
CHECKLIST_FILE = "checklist.json"
PROGRESS_FILE = "progress.md"
DECISIONS_FILE = "decisions.ndjson"
EVENTS_FILE = "events.ndjson"


class GitMissionAnchor:
    """A ``DurableState`` backed by a git repo at ``workdir``."""

    def __init__(self, workdir: str | Path) -> None:
        self.workdir = Path(workdir)
        self.anchor = self.workdir / ANCHOR_DIR

    # --- paths -----------------------------------------------------------------------
    def _path(self, name: str) -> Path:
        return self.anchor / name

    # --- DurableState API ------------------------------------------------------------
    async def initialize(self, *, title: str, description: str, items: Checklist) -> str:
        return await asyncio.to_thread(self._initialize_sync, title, description, items)

    async def read_situational_awareness(self) -> SituationSnapshot:
        return await asyncio.to_thread(self._read_sync)

    async def read_checklist(self) -> Checklist:
        """Return the full current checklist (all items, not just the open ones)."""
        return await asyncio.to_thread(self._read_checklist)

    async def append_event(self, event: EventRecord) -> None:
        await asyncio.to_thread(self._append_event_sync, event)

    async def commit_checkpoint(self, checkpoint: Checkpoint) -> str:
        return await asyncio.to_thread(self._commit_sync, checkpoint)

    # --- sync implementations (run in a thread) --------------------------------------
    def _initialize_sync(self, title: str, description: str, items: Checklist) -> str:
        git_ops.init_repo(self.workdir)
        self.anchor.mkdir(parents=True, exist_ok=True)
        self._write_checklist(items)
        self._path(PROGRESS_FILE).write_text(
            f"# Mission: {title}\n\n{description}\n\n## Progress\n\n_initialized; no work yet._\n",
            encoding="utf-8",
        )
        # Create the append-only logs (empty).
        self._path(DECISIONS_FILE).write_text("", encoding="utf-8")
        self._path(EVENTS_FILE).write_text("", encoding="utf-8")
        return git_ops.commit_all(self.workdir, "lra: initialize mission anchor")

    def _read_sync(self) -> SituationSnapshot:
        checklist = self._read_checklist()
        progress = ""
        progress_path = self._path(PROGRESS_FILE)
        if progress_path.exists():
            progress = progress_path.read_text(encoding="utf-8")
        active = next((i for i in checklist.items if i.status == "in_progress"), None)
        if active is None:
            active = checklist.next_actionable()
        return SituationSnapshot(
            head_sha=git_ops.head_sha(self.workdir),
            recent_commits=git_ops.log_oneline(self.workdir, 10),
            progress_summary=progress,
            open_items=[i for i in checklist.items if i.is_open],
            last_decisions=self._read_recent_decisions(5),
            active_item=active,
            is_complete=checklist.all_done,
        )

    def _append_event_sync(self, event: EventRecord) -> None:
        self.anchor.mkdir(parents=True, exist_ok=True)
        with self._path(EVENTS_FILE).open("a", encoding="utf-8") as fh:
            fh.write(event.model_dump_json() + "\n")

    def _commit_sync(self, checkpoint: Checkpoint) -> str:
        self.anchor.mkdir(parents=True, exist_ok=True)
        self._write_checklist(checkpoint.checklist)
        if checkpoint.progress_summary:
            self._path(PROGRESS_FILE).write_text(checkpoint.progress_summary, encoding="utf-8")
        if checkpoint.decisions:
            with self._path(DECISIONS_FILE).open("a", encoding="utf-8") as fh:
                for decision in checkpoint.decisions:
                    fh.write(decision.model_dump_json() + "\n")
        if checkpoint.events:
            with self._path(EVENTS_FILE).open("a", encoding="utf-8") as fh:
                for event in checkpoint.events:
                    fh.write(event.model_dump_json() + "\n")
        message = checkpoint.commit_message or f"lra: checkpoint {checkpoint.cycle_id}"
        return git_ops.commit_all(self.workdir, message)

    # --- helpers ---------------------------------------------------------------------
    def _write_checklist(self, checklist: Checklist) -> None:
        self._path(CHECKLIST_FILE).write_text(
            checklist.model_dump_json(indent=2), encoding="utf-8"
        )

    def _read_checklist(self) -> Checklist:
        path = self._path(CHECKLIST_FILE)
        if not path.exists():
            return Checklist()
        return Checklist.model_validate_json(path.read_text(encoding="utf-8"))

    def _read_recent_decisions(self, n: int) -> list[DecisionRecord]:
        path = self._path(DECISIONS_FILE)
        if not path.exists():
            return []
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return [DecisionRecord.model_validate_json(ln) for ln in lines[-n:]]
