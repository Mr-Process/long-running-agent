"""The multi-agent orchestrator — drives the full org through a mission (local flow).

This is the asymmetric org in action: for each checklist item it (1) fans out **read-only
Researchers** to gather context, (2) hands the briefs to the single **Lead Engineer** loop which
implements + verifies + checkpoints, then (3) on failure runs **reflection** (fed into the next
attempt) or (4) on success runs an advisory **Reviewer**. Per-role model tiers, a pre-emptive
budget governor, loop detection, and OTel spans wrap the whole thing.

It deliberately keeps coupled writes single-threaded (only the Lead writes) and parallelizes only
reads — the evidence-backed split. The durable Temporal spine runs the same composition; this is
the $0/local driver for it.
"""

from __future__ import annotations

from lra.agent.loop import AgentLoop
from lra.agent.runner import MissionSummary
from lra.agents.reflection import reflect_on_failure
from lra.agents.reviewer import Reviewer
from lra.agents.router import model_for_role
from lra.agents.team import research_fanout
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
from lra.obs.events import TraceRecorder, configure_logging
from lra.obs.otel import agent_span
from lra.state.mission_anchor import GitMissionAnchor
from lra.verify.verifier import DeterministicVerifier


class Orchestrator:
    """Runs a mission with the full org (research fan-out + Lead + review + reflection)."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        research_per_item: int = 2,
        do_review: bool = True,
    ) -> None:
        self._settings = settings or get_settings()
        self._research_per_item = research_per_item
        self._do_review = do_review

    async def run_mission(
        self,
        *,
        workdir: str,
        title: str,
        description: str,
        checklist: Checklist,
        checks: list[Check] | None = None,
        allow_egress: bool = False,
    ) -> MissionSummary:
        settings = self._settings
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

        lead_model = model_for_role("lead", settings)
        research_model = model_for_role("researcher", settings)
        review_model = model_for_role("reviewer", settings)

        write_tools = AllowListDispatcher(default_local_tools(), allow_egress=allow_egress)
        read_tools = AllowListDispatcher(
            default_local_tools(), allow_mutating=False, allow_egress=allow_egress
        )
        lead = AgentLoop(
            model=lead_model,
            dispatcher=write_tools,
            verifier=DeterministicVerifier(),
            anchor=anchor,
            ledger=ledger,
            recorder=recorder,
            max_turns=settings.max_turns_per_cycle,
        )
        reviewer = Reviewer(review_model, read_tools)

        mission_id = new_id("mission")
        ctx = ToolContext(mission_id=mission_id, session=session)
        reflections: dict[str, str] = {}
        cycles = 0
        last_head = ""
        stopped = "max_cycles"

        while cycles < settings.max_cycles:
            decision = governor.authorize_next(ledger, cycles_done=cycles)
            if not decision.allow:
                recorder.record("governor_block", mission_id=mission_id, reason=decision.reason)
                stopped = f"governor: {decision.reason}"
                break

            snapshot = await anchor.read_situational_awareness()
            if snapshot.is_complete or snapshot.active_item is None:
                stopped = "complete"
                break
            item = snapshot.active_item

            briefs: list[str] = []
            if self._research_per_item > 0:
                queries = [
                    f"Find context relevant to: {item.description}",
                    f"Find existing files/code related to: {item.description}",
                ][: self._research_per_item]
                results = await research_fanout(
                    model=research_model, dispatcher=read_tools, ctx=ctx, queries=queries
                )
                briefs = [r.brief for r in results]
                recorder.record("research", mission_id=mission_id, item=item.id, n=len(briefs))

            anchor_text = (
                f"{snapshot.progress_summary or title}\n"
                f"{reflections.get(item.id, '')}\n\n"
                f"Research briefs:\n" + "\n---\n".join(briefs)
            )

            with agent_span("cycle", mission_id=mission_id, item=item.id):
                outcome = await lead.run_cycle(
                    ctx=ctx,
                    mission_id=mission_id,
                    cycle_id=f"c{cycles + 1}",
                    anchor_text=anchor_text,
                    checks=checks,
                )
            cycles += 1
            last_head = outcome.head_sha or last_head

            if outcome.is_complete:
                stopped = "complete"
                break

            if not outcome.verified:
                reflection = await reflect_on_failure(
                    model=lead_model,
                    item_description=item.description,
                    failure_summary=f"{item.id} failed verification after {outcome.turns} turns",
                )
                reflections[item.id] = f"\nReflection on {item.id}: {reflection}\n"
                recorder.record("reflection", mission_id=mission_id, item=item.id)
                if loop_detector.observe(f"{item.id}:blocked"):
                    stopped = f"loop on item {item.id}"
                    break
            elif self._do_review:
                review = await reviewer.review(
                    diff=f"latest commit {outcome.head_sha}", criteria=item.description, ctx=ctx
                )
                recorder.record(
                    "review", mission_id=mission_id, item=item.id, blocking=review.blocking
                )

        final = await anchor.read_checklist()
        await session.close()
        items_done = sum(1 for i in final.items if i.status == "done")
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
