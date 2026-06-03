"""Durable sub-agent child workflow + fan-out helper.

Each sub-agent (Researcher/Reviewer/...) is a Temporal child workflow whose body is a single
journaled ``run_subagent`` activity — so a sub-agent is independently retried/replayed and survives
crashes. ``research_children`` fans out N children concurrently (the read-parallelism win) and
gathers their condensed briefs, tolerating individual failures.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy

with workflow.unsafe.imports_passed_through():
    from lra.durable.agent_activities import run_subagent

from lra.durable.types import SubAgentInput, SubAgentOutput

_SUBAGENT_RETRY = RetryPolicy(maximum_attempts=3)


@workflow.defn
class SubAgentWorkflow:
    """Runs one sub-agent durably."""

    @workflow.run
    async def run(self, inp: SubAgentInput) -> SubAgentOutput:
        return await workflow.execute_activity(
            run_subagent,
            inp,
            start_to_close_timeout=timedelta(minutes=15),
            retry_policy=_SUBAGENT_RETRY,
        )


async def research_children(inputs: list[SubAgentInput]) -> list[SubAgentOutput]:
    """Fan out sub-agent child workflows concurrently and gather their briefs (failures dropped)."""
    coros = [
        workflow.execute_child_workflow(
            SubAgentWorkflow.run,
            inp,
            id=f"subagent:{inp.mission_id}:{inp.role_name}:{index}",
        )
        for index, inp in enumerate(inputs)
    ]
    results = await asyncio.gather(*coros, return_exceptions=True)
    return [r for r in results if isinstance(r, SubAgentOutput)]
