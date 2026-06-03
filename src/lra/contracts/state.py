"""The durable-state contract — the mission's source of truth, outside the context window.

The context window is a lossy cache. Everything load-bearing lives here instead: a structured
progress file, a machine-readable checklist, a decision log, and an append-only event log — all
committed to git. The agent re-reads this every cycle ("assume interruption"), so a crash,
reboot, or context compaction is a routine no-op: situational awareness is reconstructed in
seconds from ``read_situational_awareness()``.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

ItemStatus = Literal["todo", "in_progress", "blocked", "done"]


class ChecklistItem(BaseModel):
    """One mission work-unit; flips to ``done`` only after deterministic verification."""

    id: str
    description: str
    status: ItemStatus = "todo"
    # IDs of the checks (see contracts.verify.Check) that proved this item done.
    verified_by: list[str] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)
    attempts: int = 0
    notes: str = ""
    schema_version: int = 1

    @property
    def is_open(self) -> bool:
        return self.status in ("todo", "in_progress", "blocked")


class Checklist(BaseModel):
    """The ordered set of mission items."""

    items: list[ChecklistItem] = Field(default_factory=list)
    schema_version: int = 1

    def next_actionable(self) -> ChecklistItem | None:
        """Return the first open item whose dependencies are all done, else None."""
        done = {i.id for i in self.items if i.status == "done"}
        for item in self.items:
            if item.is_open and all(dep in done for dep in item.depends_on):
                return item
        return None

    @property
    def all_done(self) -> bool:
        return bool(self.items) and all(i.status == "done" for i in self.items)


class DecisionRecord(BaseModel):
    """A durable, never-compacted record of an implicit design decision (anti-drift).

    Compaction drops implicit action-level decisions — the dangerous ones. Externalizing them
    here means later work can be checked against them for contradictions.
    """

    decision: str
    rationale: str
    alternatives_rejected: str = ""
    affected: list[str] = Field(default_factory=list)
    cycle_id: str = ""


class EventRecord(BaseModel):
    """One entry in the append-only episodic event log."""

    kind: str
    cycle_id: str = ""
    payload: dict[str, object] = Field(default_factory=dict)
    # Pointer to a large blob in the object store (claim-check), to keep the log compact.
    payload_ref: str | None = None


class SituationSnapshot(BaseModel):
    """Reconstructed situational awareness: what a fresh agent needs to resume coherently."""

    head_sha: str
    recent_commits: list[str] = Field(default_factory=list)
    progress_summary: str = ""
    open_items: list[ChecklistItem] = Field(default_factory=list)
    last_decisions: list[DecisionRecord] = Field(default_factory=list)
    active_item: ChecklistItem | None = None
    is_complete: bool = False


class Checkpoint(BaseModel):
    """The inputs to one atomic checkpoint commit."""

    cycle_id: str
    progress_summary: str
    checklist: Checklist
    decisions: list[DecisionRecord] = Field(default_factory=list)
    events: list[EventRecord] = Field(default_factory=list)
    commit_message: str = ""
    committed_at: datetime | None = None


@runtime_checkable
class DurableState(Protocol):
    """Read/write the mission's durable source of truth. Impl: ``src/lra/state/``."""

    async def initialize(self, *, title: str, description: str, items: Checklist) -> str:
        """Create the anchor (progress/checklist/decisions/events) and return the baseline sha."""
        ...

    async def read_situational_awareness(self) -> SituationSnapshot:
        """Reconstruct full mission awareness from git + the anchor files (seconds, any restart)."""
        ...

    async def append_event(self, event: EventRecord) -> None:
        """Append to the episodic event log (not necessarily committed immediately)."""
        ...

    async def commit_checkpoint(self, checkpoint: Checkpoint) -> str:
        """Atomically write the updated anchor and commit it; return the new commit sha."""
        ...
