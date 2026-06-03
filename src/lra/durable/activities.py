"""Temporal activities — where all the non-deterministic work happens.

The cycle activity runs the REAL integrated ``AgentLoop`` (model → tools-in-sandbox → deterministic
verify → git checkpoint). Every effect lives here (never in workflow code), so each is journaled,
retried, and replay-from-cache after a crash. The cycle is naturally **idempotent**: it always
reads fresh situational awareness from git and advances the next actionable item, so a retried
activity continues from the current committed state — never double-applying a step.
"""

from __future__ import annotations

from temporalio import activity

from lra.agent.loop import AgentLoop
from lra.contracts.tools import ToolContext
from lra.contracts.verify import Check
from lra.durable.types import CycleInput, CycleResult
from lra.execution.dispatcher import AllowListDispatcher
from lra.execution.sandbox_local import LocalSandbox
from lra.execution.tools import default_local_tools
from lra.model import build_provider
from lra.state.mission_anchor import GitMissionAnchor
from lra.verify.verifier import DeterministicVerifier


async def _execute_cycle(inp: CycleInput) -> CycleResult:
    """Advance the mission by one verified item via the real agent loop; idempotent."""
    anchor = GitMissionAnchor(inp.workdir)
    snapshot = await anchor.read_situational_awareness()

    if snapshot.is_complete or snapshot.active_item is None:
        checklist = await anchor.read_checklist()
        done = sum(1 for i in checklist.items if i.status == "done")
        return CycleResult(
            item_id=None,
            advanced=False,
            head_sha=snapshot.head_sha,
            is_complete=True,
            items_done=done,
            items_total=len(checklist.items),
            note="nothing actionable",
        )

    session = await LocalSandbox().open(workdir=inp.workdir)
    loop = AgentLoop(
        model=build_provider(),
        dispatcher=AllowListDispatcher(default_local_tools()),
        verifier=DeterministicVerifier(),
        anchor=anchor,
    )
    checks = [
        Check(name=(cmd[0] if cmd else "check"), command=cmd) for cmd in inp.check_commands
    ]
    anchor_text = snapshot.progress_summary or f"Mission {inp.mission_id}"
    try:
        outcome = await loop.run_cycle(
            ctx=ToolContext(mission_id=inp.mission_id, session=session),
            mission_id=inp.mission_id,
            cycle_id=inp.cycle_id,
            anchor_text=anchor_text,
            checks=checks,
        )
    finally:
        await session.close()

    checklist = await anchor.read_checklist()
    done = sum(1 for i in checklist.items if i.status == "done")
    return CycleResult(
        item_id=outcome.item_id,
        advanced=outcome.advanced,
        head_sha=outcome.head_sha,
        is_complete=outcome.is_complete,
        items_done=done,
        items_total=len(checklist.items),
        note=f"verified={outcome.verified} tools={outcome.tool_calls}",
    )


@activity.defn
async def run_agent_cycle(inp: CycleInput) -> CycleResult:
    """Activity wrapper around one idempotent agent cycle."""
    return await _execute_cycle(inp)
