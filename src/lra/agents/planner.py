"""The Planner: mission intake (a task description → a verifiable checklist).

Asks the model to decompose the mission into small, ordered, independently-verifiable items as a
JSON array. Parsing is robust and never crashes: if the model returns nothing usable, it falls
back to a single item built from the description, so a mission can always start.
"""

from __future__ import annotations

import json

from lra.agents.roles import ROLES
from lra.contracts.model import ModelMessage, ModelProvider
from lra.contracts.state import Checklist, ChecklistItem

_PLANNER_INSTRUCTIONS = (
    "Decompose the mission into 3-15 small, ordered, independently-verifiable steps.\n"
    "Reply with ONLY a JSON array; each element: "
    '{"description": "<imperative step>", "depends_on": ["<earlier index as 2-digit id>", ...]}.\n'
    "No prose, no code fences."
)


def parse_checklist(text: str) -> list[ChecklistItem]:
    """Extract a checklist from model output; assign 2-digit ids; tolerate messy output."""
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
        except ValueError:
            parsed = None
        if isinstance(parsed, list):
            items: list[ChecklistItem] = []
            for index, entry in enumerate(parsed, start=1):
                item_id = f"{index:02d}"
                if isinstance(entry, dict):
                    description = str(entry.get("description") or entry.get("step") or "").strip()
                    raw_deps = entry.get("depends_on", [])
                    deps = [str(d) for d in raw_deps] if isinstance(raw_deps, list) else []
                else:
                    description = str(entry).strip()
                    deps = []
                if description:
                    items.append(
                        ChecklistItem(id=item_id, description=description, depends_on=deps)
                    )
            if items:
                return items
    return []


class Planner:
    """Turns a mission into a checklist using the model (with a safe fallback)."""

    def __init__(self, model: ModelProvider) -> None:
        self._model = model

    async def plan(self, *, title: str, description: str, acceptance: str = "") -> Checklist:
        messages = [
            ModelMessage(role="system", content=ROLES["planner"].system_prompt),
            ModelMessage(
                role="user",
                content=(
                    f"Mission: {title}\n\n{description}\n\n"
                    f"Definition of done: {acceptance or '(use your judgment)'}\n\n"
                    f"{_PLANNER_INSTRUCTIONS}"
                ),
            ),
        ]
        result = await self._model.complete(messages)
        items = parse_checklist(result.text)
        if not items:
            # Never fail to produce a plan; degrade to a single item.
            items = [ChecklistItem(id="01", description=description.strip() or title.strip())]
        return Checklist(items=items)
