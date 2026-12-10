"""A generic sub-agent: runs a role's bounded ReAct loop and returns a condensed brief.

Read-only roles (researcher/reviewer/auditor) use this directly — they investigate via tools and
return a ~1-2K-token brief, never writing the integration line. It reuses the same action parser
as the Lead's loop, with the role's system prompt and a scoped (egress-policy) dispatcher.
"""

from __future__ import annotations

from dataclasses import dataclass

from lra.agent.loop import parse_action
from lra.agent.prompt import ACTION_INSTRUCTIONS, render_tools
from lra.agents.roles import RoleSpec
from lra.contracts.model import ModelMessage, ModelProvider, ToolCall
from lra.contracts.tools import ToolContext, ToolDispatcher

_OBSERVATION_CAP = 4000
_BRIEF_CAP = 8000


@dataclass
class SubAgentResult:
    role: str
    brief: str
    tool_calls: int
    turns: int


class SubAgent:
    """Runs one role as a bounded, read-or-scoped loop returning a condensed artifact."""

    def __init__(
        self,
        *,
        role: RoleSpec,
        model: ModelProvider,
        dispatcher: ToolDispatcher,
        max_turns: int | None = None,
    ) -> None:
        self._role = role
        self._model = model
        self._dispatcher = dispatcher
        self._max_turns = max_turns or role.max_turns

    async def run(
        self, *, objective: str, ctx: ToolContext, extra_context: str = ""
    ) -> SubAgentResult:
        specs = self._dispatcher.specs()
        system = (
            f"{self._role.system_prompt}\n\n"
            f"Available tools:\n{render_tools(specs)}\n\n"
            f"{ACTION_INSTRUCTIONS}"
        )
        messages = [
            ModelMessage(role="system", content=system),
            ModelMessage(role="user", content=f"{objective}\n\n{extra_context}".strip()),
        ]

        tool_calls = 0
        turns = 0
        brief = ""
        for turns in range(1, self._max_turns + 1):
            result = await self._model.complete(messages)
            action = parse_action(result.text, result.tool_calls)
            if action.tool is None:
                # Done signal, or a reply we could not parse — either way the investigation stops
                # here; an unparseable reply is reported as its raw text, not as a fake summary.
                brief = action.summary if action.done else result.text
                break
            call = ToolCall(
                id=f"{self._role.name}-{turns}", name=action.tool, arguments=action.arguments
            )
            tool_result = await self._dispatcher.dispatch(call, ctx)
            tool_calls += 1
            observation = (tool_result.content or tool_result.error or "")[:_OBSERVATION_CAP]
            messages.append(ModelMessage(role="assistant", content=result.text))
            messages.append(
                ModelMessage(role="user", content=f"OBSERVATION ({action.tool}): {observation}")
            )

        return SubAgentResult(
            role=self._role.name, brief=brief[:_BRIEF_CAP], tool_calls=tool_calls, turns=turns
        )
