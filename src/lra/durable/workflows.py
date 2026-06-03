"""The durable control plane: ``MissionWorkflow``.

A deterministic scheduler — NO LLM/tool/IO in this body. It repeatedly dispatches one
``run_agent_cycle`` activity, tracks how many cycles have run, and Continue-As-News periodically
to keep the event history bounded across a weeks-long run. Because the activity is idempotent and
journaled, a worker/host crash mid-cycle is recovered by Temporal replay: completed activities are
returned from cache (not re-executed, not re-billed), and the loop continues exactly.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy

# The activity module pulls in git/model/etc.; pass it through the workflow sandbox unchanged
# rather than letting the sandbox re-import (and reject) its non-deterministic dependencies.
with workflow.unsafe.imports_passed_through():
    from lra.durable.activities import run_agent_cycle

from lra.durable.signals import (
    QUERY_STATUS,
    SIGNAL_HUMAN_DECISION,
    STATUS_RUNNING,
    STATUS_WAITING_ON_HUMAN,
)
from lra.durable.types import CycleInput, MissionInput, MissionResult, MissionState

_CYCLE_RETRY = RetryPolicy(
    initial_interval=timedelta(seconds=1),
    maximum_interval=timedelta(seconds=30),
    backoff_coefficient=2.0,
    maximum_attempts=10,
)


@workflow.defn
class MissionWorkflow:
    """Long-lived orchestrator for one mission."""

    def __init__(self) -> None:
        self._cycles_done = 0
        self._last_item: str | None = None
        self._status = STATUS_RUNNING
        self._pending_decision: str | None = None

    @workflow.run
    async def run(self, inp: MissionInput, state: MissionState | None = None) -> MissionResult:
        state = state or MissionState()
        self._cycles_done = state.cycles_done

        while True:
            if state.cycles_done >= inp.max_cycles:
                # Hit the iteration ceiling without completing — return what we have.
                return await self._terminal(inp, state, completed=False)

            result = await workflow.execute_activity(
                run_agent_cycle,
                CycleInput(
                    mission_id=inp.mission_id,
                    workdir=inp.workdir,
                    cycle_id=f"c{state.cycles_done + 1}",
                    check_commands=inp.check_commands,
                ),
                start_to_close_timeout=timedelta(minutes=10),
                retry_policy=_CYCLE_RETRY,
            )
            state.cycles_done += 1
            self._cycles_done = state.cycles_done
            self._last_item = result.item_id

            if result.is_complete:
                return MissionResult(
                    mission_id=inp.mission_id,
                    completed=True,
                    cycles=state.cycles_done,
                    head_sha=result.head_sha,
                    items_done=result.items_done,
                    items_total=result.items_total,
                )

            # Bound event-history growth over long runs: roll over to a fresh execution,
            # carrying only the compact state (pointers), never the history.
            if state.cycles_done % inp.cycles_before_can == 0:
                workflow.continue_as_new(args=[inp, state])

    async def _terminal(
        self, inp: MissionInput, state: MissionState, *, completed: bool
    ) -> MissionResult:
        # Incomplete exit (hit max_cycles); counts are summarized from workflow state only.
        return MissionResult(
            mission_id=inp.mission_id,
            completed=completed,
            cycles=state.cycles_done,
            head_sha="",
            items_done=0,
            items_total=0,
        )

    @workflow.query
    def cycles_done(self) -> int:
        """Live count of completed cycles (works mid-run and after completion)."""
        return self._cycles_done

    @workflow.query
    def last_item(self) -> str | None:
        """The id of the most recently advanced checklist item."""
        return self._last_item

    # --- durable human-in-the-loop -------------------------------------------------------
    @workflow.query(name=QUERY_STATUS)
    def status(self) -> str:
        """Current status — lets a human distinguish SLEEPING from WAITING_ON_HUMAN."""
        return self._status

    @workflow.signal(name=SIGNAL_HUMAN_DECISION)
    def human_decision(self, decision: str) -> None:
        """Resolve an open HITL gate with a human decision (approve/reject/abort)."""
        self._pending_decision = decision

    async def await_human_gate(
        self, *, question: str, default_action: str, timeout_seconds: int
    ) -> str:
        """Park on a human decision (visibly WAITING_ON_HUMAN); apply the default on timeout.

        Durable: survives crashes/restarts for days at zero cost, and a queryable status means a
        parked-on-human gate is never mistaken for a healthy durable sleep.
        """
        self._pending_decision = None
        self._status = STATUS_WAITING_ON_HUMAN
        try:
            await workflow.wait_condition(
                lambda: self._pending_decision is not None,
                timeout=timedelta(seconds=timeout_seconds),
            )
        except asyncio.TimeoutError:
            self._status = STATUS_RUNNING
            return default_action
        decision = self._pending_decision or default_action
        self._status = STATUS_RUNNING
        return decision
