"""Parallel read fan-out — the one place multi-agent genuinely wins.

Spawns N read-only sub-agents concurrently (each an isolated investigation) and returns their
condensed briefs. This is the orchestrator-worker pattern applied ONLY to side-effect-free reads;
coupled writes stay single-threaded on the Lead. In the durable build each sub-agent is a Temporal
child workflow; here it's ``asyncio.gather`` for the local runner.
"""

from __future__ import annotations

import asyncio

from lra.agents.roles import ROLES, RoleSpec
from lra.agents.subagent import SubAgent, SubAgentResult
from lra.contracts.model import ModelProvider
from lra.contracts.tools import ToolContext, ToolDispatcher


async def research_fanout(
    *,
    model: ModelProvider,
    dispatcher: ToolDispatcher,
    ctx: ToolContext,
    queries: list[str],
    role: RoleSpec | None = None,
) -> list[SubAgentResult]:
    """Investigate ``queries`` in parallel; return one brief per query (failures filtered out)."""
    role = role or ROLES["researcher"]
    agents = [SubAgent(role=role, model=model, dispatcher=dispatcher) for _ in queries]
    results = await asyncio.gather(
        *(
            agent.run(objective=query, ctx=ctx)
            for agent, query in zip(agents, queries, strict=True)
        ),
        return_exceptions=True,
    )
    return [r for r in results if isinstance(r, SubAgentResult)]
