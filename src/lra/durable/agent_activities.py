"""Activity that runs a sub-agent (the non-deterministic body of a sub-agent child workflow)."""

from __future__ import annotations

from temporalio import activity

from lra.agents.roles import ROLES
from lra.agents.subagent import SubAgent
from lra.contracts.tools import ToolContext
from lra.durable.types import SubAgentInput, SubAgentOutput
from lra.execution.dispatcher import AllowListDispatcher
from lra.execution.factory import build_sandbox
from lra.execution.tools import default_local_tools
from lra.model import build_provider


@activity.defn
async def run_subagent(inp: SubAgentInput) -> SubAgentOutput:
    """Construct + run one sub-agent and return its condensed brief."""
    role = ROLES[inp.role_name]
    session = await build_sandbox(allow_egress=inp.allow_egress).open(workdir=inp.workdir)
    dispatcher = AllowListDispatcher(
        default_local_tools(),
        allow_mutating=role.allow_mutating,
        allow_egress=role.allow_egress and inp.allow_egress,
    )
    agent = SubAgent(role=role, model=build_provider(), dispatcher=dispatcher)
    try:
        result = await agent.run(
            objective=inp.objective,
            ctx=ToolContext(mission_id=inp.mission_id, session=session),
        )
    finally:
        await session.close()
    return SubAgentOutput(
        role=result.role, brief=result.brief, tool_calls=result.tool_calls, turns=result.turns
    )
