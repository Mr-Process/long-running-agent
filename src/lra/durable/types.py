"""Serializable types that cross the Temporal boundary.

Plain dataclasses with primitive fields only, so Temporal's default JSON converter handles them
and the workflow sandbox can import this module with zero non-determinism. Rich pydantic models
(Checklist, etc.) live in the durable git anchor and are read/written *inside activities*, never
passed through workflow code.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MissionInput:
    """Starts a mission; the anchor + checklist must already be initialized at ``workdir``."""

    mission_id: str
    workdir: str
    max_cycles: int = 1000
    # Continue-As-New after this many cycles, to keep Temporal event history bounded over weeks.
    cycles_before_can: int = 200
    # Deterministic verification commands (each an argv) the verifier runs to gate each item.
    # Empty = no checks (items advance on the agent's done-signal; the Phase-0 behavior).
    check_commands: list[list[str]] = field(default_factory=list)


@dataclass
class MissionState:
    """State carried across Continue-As-New (pointers only — never history)."""

    cycles_done: int = 0


@dataclass
class CycleInput:
    """One agent-cycle invocation."""

    mission_id: str
    workdir: str
    cycle_id: str
    check_commands: list[list[str]] = field(default_factory=list)


@dataclass
class CycleResult:
    """The small, journaled result of one cycle (no raw transcripts — pointers/summary only)."""

    item_id: str | None
    advanced: bool
    head_sha: str
    is_complete: bool
    items_done: int
    items_total: int
    note: str = ""


@dataclass
class MissionResult:
    """Terminal mission summary."""

    mission_id: str
    completed: bool
    cycles: int
    head_sha: str
    items_done: int
    items_total: int


@dataclass
class SubAgentInput:
    """Input to a durable sub-agent child workflow (a typed task contract, journaled)."""

    role_name: str
    objective: str
    workdir: str
    mission_id: str
    allow_egress: bool = False


@dataclass
class SubAgentOutput:
    """The condensed artifact a sub-agent returns (no raw transcripts)."""

    role: str
    brief: str
    tool_calls: int
    turns: int
