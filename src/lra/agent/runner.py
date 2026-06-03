"""A local (non-Temporal) mission runner.

Drives the ``AgentLoop`` cycle-by-cycle until the mission completes, the budget governor refuses
the next step, or a loop is detected. This is the simplest way to run a real mission end-to-end at
$0 (stub/Ollama) on one machine — no Temporal server required. The durable spine runs the same
loop inside an activity; this runner is for dev, demos, and CI.
"""

from __future__ import annotations

from dataclasses import dataclass

from lra.agent.loop import AgentLoop
from lra.agents.planner import Planner
from lra.config import Settings, get_settings
from lra.contracts.state import Checklist
from lra.contracts.tools import ToolContext
from lra.contracts.verify import Check
from lra.execution.dispatcher import AllowListDispatcher
from lra.execution.sandbox_local import LocalSandbox
from lra.execution.tools import default_local_tools
from lra.governor.cost import CostLedger
from lra.governor.governor import BudgetGovernor, LoopDetector
from lra.ids import new_id
from lra.model import build_provider
from lra.obs.events import TraceRecorder, configure_logging
from lra.state.mission_anchor import GitMissionAnchor
from lra.verify.verifier import DeterministicVerifier


@dataclass
class MissionSummary:
    """Terminal summary of a locally-run mission."""

    mission_id: str
    completed: bool
    cycles: int
    items_done: int
    items_total: int
    total_usd: float
    head_sha: str
    stopped_reason: str
    trace_jsonl: str


async def run_mission_local(
    *,
    workdir: str,
    title: str,
    description: str,
    checklist: Checklist,
    checks: list[Check] | None = None,
    settings: Settings | None = None,
    anchor_text: str | None = None,
    allow_egress: bool = False,
) -> MissionSummary:
    """Initialize the anchor and run cycles until done / blocked / over-budget / looping."""
    settings = settings or get_settings()
    configure_logging()
    recorder = TraceRecorder()
    ledger = CostLedger()
    governor = BudgetGovernor(
        ceiling_usd=settings.budget_usd_ceiling, max_cycles=settings.max_cycles
    )
    loop_detector = LoopDetector(threshold=settings.stall_limit)

    anchor = GitMissionAnchor(workdir)
    await anchor.initialize(title=title, description=description, items=checklist)

    session = await LocalSandbox().open(workdir=workdir)
    dispatcher = AllowListDispatcher(default_local_tools(), allow_egress=allow_egress)
    loop = AgentLoop(
        model=build_provider(settings),
        dispatcher=dispatcher,
        verifier=DeterministicVerifier(),
        anchor=anchor,
        ledger=ledger,
        recorder=recorder,
        max_turns=settings.max_turns_per_cycle,
    )

    mission_id = new_id("mission")
    ctx = ToolContext(mission_id=mission_id, session=session)
    text = anchor_text or f"Mission: {title}\n\n{description}"

    cycles = 0
    last_head = ""
    stopped = "max_cycles"
    while cycles < settings.max_cycles:
        decision = governor.authorize_next(ledger, cycles_done=cycles)
        if not decision.allow:
            recorder.record("governor_block", mission_id=mission_id, reason=decision.reason)
            stopped = f"governor: {decision.reason}"
            break

        outcome = await loop.run_cycle(
            ctx=ctx,
            mission_id=mission_id,
            cycle_id=f"c{cycles + 1}",
            anchor_text=text,
            checks=checks,
        )
        cycles += 1
        last_head = outcome.head_sha or last_head

        if outcome.is_complete:
            stopped = "complete"
            break
        # Stop if the same item keeps failing verification (stuck/looping).
        if not outcome.verified and loop_detector.observe(f"{outcome.item_id}:blocked"):
            recorder.record("loop_detected", mission_id=mission_id, item_id=outcome.item_id or "")
            stopped = f"loop on item {outcome.item_id}"
            break

    final = await anchor.read_checklist()
    await session.close()
    items_done = sum(1 for item in final.items if item.status == "done")
    return MissionSummary(
        mission_id=mission_id,
        completed=bool(final.items) and items_done == len(final.items),
        cycles=cycles,
        items_done=items_done,
        items_total=len(final.items),
        total_usd=ledger.total_usd,
        head_sha=last_head,
        stopped_reason=stopped,
        trace_jsonl=recorder.to_jsonl(),
    )


async def plan_and_run_local(
    *,
    workdir: str,
    title: str,
    task: str,
    checks: list[Check] | None = None,
    settings: Settings | None = None,
    allow_egress: bool = False,
) -> MissionSummary:
    """Mission intake → execution: the Planner decomposes ``task`` into a checklist, then run it."""
    settings = settings or get_settings()
    checklist = await Planner(build_provider(settings)).plan(title=title, description=task)
    return await run_mission_local(
        workdir=workdir,
        title=title,
        description=task,
        checklist=checklist,
        checks=checks,
        settings=settings,
        allow_egress=allow_egress,
    )
