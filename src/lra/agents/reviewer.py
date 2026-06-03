"""The independent Reviewer + Tester role wrappers.

Both run in FRESH context (no shared trace with the author) — the highest-leverage reliability
investment. They're thin wrappers over ``SubAgent`` with the role's prompt and a scoped dispatcher;
the Reviewer returns blocking/advisory findings, the Tester adds independent tests.
"""

from __future__ import annotations

from dataclasses import dataclass

from lra.agents.roles import ROLES
from lra.agents.subagent import SubAgent
from lra.contracts.model import ModelProvider
from lra.contracts.tools import ToolContext, ToolDispatcher

_DIFF_CAP = 8000


@dataclass
class ReviewResult:
    brief: str
    blocking: bool
    tool_calls: int


class Reviewer:
    """Adversarial, fresh-context diff review."""

    def __init__(self, model: ModelProvider, dispatcher: ToolDispatcher) -> None:
        self._agent = SubAgent(role=ROLES["reviewer"], model=model, dispatcher=dispatcher)

    async def review(self, *, diff: str, criteria: str, ctx: ToolContext) -> ReviewResult:
        result = await self._agent.run(
            objective=(
                "Review the diff against the acceptance criteria. Identify correctness, security, "
                "and scope issues. Prefix any blocking issue with 'BLOCK:'."
            ),
            ctx=ctx,
            extra_context=f"Acceptance criteria: {criteria}\n\nDIFF:\n{diff[:_DIFF_CAP]}",
        )
        blocking = "block:" in result.brief.lower() or "blocking" in result.brief.lower()
        return ReviewResult(brief=result.brief, blocking=blocking, tool_calls=result.tool_calls)


class Tester:
    """Generates adversarial/property tests independent of the implementation."""

    def __init__(self, model: ModelProvider, dispatcher: ToolDispatcher) -> None:
        self._agent = SubAgent(role=ROLES["tester"], model=model, dispatcher=dispatcher)

    async def add_tests(self, *, feature: str, ctx: ToolContext) -> str:
        result = await self._agent.run(
            objective=(
                f"Write adversarial/property tests for: {feature}. Use the write_file tool to add "
                "NEW test files only; never edit the existing harness."
            ),
            ctx=ctx,
        )
        return result.brief
