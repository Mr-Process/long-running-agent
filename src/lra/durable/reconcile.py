"""CAN-orphan reconciliation.

When the orchestrator Continue-As-News (or recovers from a crash), an in-flight sub-agent may have
left real-world side effects (a pushed branch) that the journal doesn't fully own. Before
re-spawning any ``in_progress`` ticket, reconcile against ACTUAL git state: adopt a ticket whose
branch exists, re-spawn one whose branch is missing. This makes re-derivation idempotent against
external state rather than blindly trusting the checklist.
"""

from __future__ import annotations

from dataclasses import dataclass

from lra.state import git_ops


@dataclass
class ReconcileAction:
    ticket_id: str
    action: str  # "adopt" | "respawn"
    detail: str


def reconcile_in_flight(
    workdir: str, in_progress: list[tuple[str, str | None]]
) -> list[ReconcileAction]:
    """For each (ticket_id, branch) still in progress, decide adopt vs re-spawn from real git."""
    branches = set(git_ops.list_branches(workdir))
    actions: list[ReconcileAction] = []
    for ticket_id, branch in in_progress:
        if branch is None:
            actions.append(ReconcileAction(ticket_id, "respawn", "no branch recorded"))
        elif branch in branches:
            actions.append(ReconcileAction(ticket_id, "adopt", f"branch {branch!r} exists"))
        else:
            actions.append(ReconcileAction(ticket_id, "respawn", f"branch {branch!r} missing"))
    return actions
