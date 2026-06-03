"""``AllowListDispatcher`` — the safety gate every tool call passes through.

Enforces (in code, below the model — never via a system prompt that can be prompt-injected):
- an explicit allow-list of tool names;
- mutating-tool and egress (network) policy, both deny-able (egress is default-deny);
- minimal argument validation (required keys present);
and guarantees the agent loop never crashes on a tool error (failures return as ``ToolResult``).
"""

from __future__ import annotations

from collections.abc import Iterable

from lra.contracts.model import ToolCall
from lra.contracts.tools import Tool, ToolContext, ToolResult, ToolSpec


class AllowListDispatcher:
    """A ``ToolDispatcher`` with an allow-list and mutating/egress policy."""

    def __init__(
        self,
        tools: Iterable[Tool],
        *,
        allow: set[str] | None = None,
        allow_mutating: bool = True,
        allow_egress: bool = False,
    ) -> None:
        self._tools: dict[str, Tool] = {t.spec.name: t for t in tools}
        self._allow = allow  # None => every registered tool is allowed
        self._allow_mutating = allow_mutating
        self._allow_egress = allow_egress

    def _permitted(self, name: str) -> bool:
        return self._allow is None or name in self._allow

    def specs(self) -> list[ToolSpec]:
        return [tool.spec for name, tool in self._tools.items() if self._permitted(name)]

    async def dispatch(self, call: ToolCall, ctx: ToolContext) -> ToolResult:
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolResult.failure(f"unknown tool: {call.name!r}")
        if not self._permitted(call.name):
            return ToolResult.failure(f"tool not allowed: {call.name!r}")
        if tool.spec.mutating and not self._allow_mutating:
            return ToolResult.failure(f"mutating tools are disabled: {call.name!r}")
        if tool.spec.egress and not self._allow_egress:
            return ToolResult.failure(f"egress is disabled (default-deny): {call.name!r}")

        missing = _missing_required(tool.spec.parameters, call.arguments)
        if missing:
            return ToolResult.failure(f"missing required args for {call.name!r}: {sorted(missing)}")

        try:
            return await tool.run(call.arguments, ctx)
        except Exception as exc:  # noqa: BLE001 - a tool failure must never crash the agent loop
            return ToolResult.failure(f"{type(exc).__name__}: {exc}")


def _missing_required(parameters: dict[str, object], arguments: dict[str, object]) -> set[str]:
    """Return required parameter names (per JSON Schema) absent from ``arguments``."""
    required = parameters.get("required", [])
    if not isinstance(required, list):
        return set()
    return {str(name) for name in required if name not in arguments}
