"""Prompt construction for the agent loop.

Provider-agnostic: tools are described in text and the model is asked to reply with a single JSON
action (use a tool) or a done signal. This works uniformly across stub / Ollama / Claude without
depending on any one provider's native tool-calling schema (native ``tool_calls`` are also honored
when a backend returns them). The mission anchor is recited every cycle to fight drift.
"""

from __future__ import annotations

from lra.contracts.model import ModelMessage
from lra.contracts.state import ChecklistItem, SituationSnapshot
from lra.contracts.tools import ToolSpec

ACTION_INSTRUCTIONS = (
    "You act by replying with EXACTLY ONE JSON object and nothing else.\n"
    'To use a tool: {"tool": "<name>", "arguments": { ... }}\n'
    'When the item is fully done: {"done": true, "summary": "<what you did>"}\n'
    "Take one action per reply. Prefer reading/searching before writing."
)


def render_tools(specs: list[ToolSpec]) -> str:
    lines: list[str] = []
    for spec in specs:
        props = spec.parameters.get("properties", {}) if isinstance(spec.parameters, dict) else {}
        lines.append(f"- {spec.name}: {spec.description} (args: {props})")
    return "\n".join(lines) if lines else "(no tools available)"


def build_messages(
    *,
    anchor_text: str,
    snapshot: SituationSnapshot,
    item: ChecklistItem,
    specs: list[ToolSpec],
) -> list[ModelMessage]:
    """Build the initial messages for one cycle: anchor recitation + active item + tools."""
    system = (
        f"{anchor_text}\n\n"
        f"You are the Lead Engineer. Make verified progress on ONE checklist item per cycle.\n\n"
        f"Available tools:\n{render_tools(specs)}\n\n"
        f"{ACTION_INSTRUCTIONS}"
    )
    recent = "\n".join(snapshot.recent_commits[:10]) or "(none yet)"
    user = (
        f"Active checklist item: [{item.id}] {item.description}\n\n"
        f"Recent commits:\n{recent}\n\n"
        f"Work this item using the tools, then signal done."
    )
    return [
        ModelMessage(role="system", content=system),
        ModelMessage(role="user", content=user),
    ]
