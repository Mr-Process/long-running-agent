"""The integrated inner agent loop: gather → act (tool loop) → verify → checkpoint.

This is where the model, tools, sandbox, verifier, and durable anchor come together for ONE
cycle of work on ONE checklist item. It is deliberately decoupled from Temporal (so it's unit
testable on its own); the durable spine calls it from inside an activity. An item is marked
``done`` ONLY when the deterministic verifier is green — otherwise it's ``blocked`` and recorded
as an attempt (so a later cycle, or a human, can pick it up).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from lra.agent.prompt import build_messages
from lra.contracts.model import ModelMessage, ModelProvider, ToolCall
from lra.contracts.state import Checkpoint, EventRecord
from lra.contracts.tools import ToolContext, ToolDispatcher
from lra.contracts.verify import Check, VerificationResult, Verifier
from lra.governor.cost import CostLedger
from lra.obs.events import TraceRecorder
from lra.state.mission_anchor import GitMissionAnchor

_OBSERVATION_CAP = 4000
_MAX_UNPARSED_RETRIES = 2


@dataclass
class Action:
    """A parsed model action: either a tool call or a done signal."""

    done: bool = False
    tool: str | None = None
    arguments: dict[str, object] = field(default_factory=dict)
    summary: str = ""


@dataclass
class CycleOutcome:
    """The result of one agent cycle."""

    item_id: str | None
    advanced: bool
    verified: bool
    is_complete: bool
    head_sha: str
    tool_calls: int
    turns: int


def _json_candidates(text: str) -> list[str]:
    """Yield balanced ``{...}`` substrings in order, honouring quotes and nested braces.

    Scanning for balance beats ``find('{')``/``rfind('}')``: prose before or after the payload, or a
    second object later in the reply, no longer breaks parsing, and a string containing braces
    (a tool argument, say) is not mistaken for structure.
    """
    candidates: list[str] = []
    depth = 0
    start = -1
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth:
            depth -= 1
            if depth == 0 and start != -1:
                candidates.append(text[start : index + 1])
                start = -1
    return candidates


def _extract_json(text: str) -> dict[str, object] | None:
    """Return the first balanced JSON object in ``text`` that parses, or None."""
    for candidate in _json_candidates(text):
        try:
            parsed = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def parse_action(text: str, native_tool_calls: list[ToolCall]) -> Action:
    """Interpret a model turn as an Action (native tool-calls take precedence over JSON text)."""
    if native_tool_calls:
        first = native_tool_calls[0]
        return Action(tool=first.name, arguments=dict(first.arguments))
    obj = _extract_json(text)
    if obj is None:
        # A reply we cannot parse is NOT a completion signal: treating it as one silently ends the
        # cycle with the item unverified. Surface it so the loop retries / a human can look.
        return Action(done=False, summary=f"unparseable model reply: {text[:200]}")
    if obj.get("done") is True:
        return Action(done=True, summary=str(obj.get("summary", "")))
    tool = obj.get("tool")
    if isinstance(tool, str):
        raw_args = obj.get("arguments", {})
        arguments: dict[str, object] = raw_args if isinstance(raw_args, dict) else {}
        return Action(tool=tool, arguments=arguments)
    return Action(done=False, summary=f"no tool or done in reply: {text[:200]}")


class AgentLoop:
    """Runs one verified cycle of work using a model + tools + sandbox + verifier + anchor."""

    def __init__(
        self,
        *,
        model: ModelProvider,
        dispatcher: ToolDispatcher,
        verifier: Verifier,
        anchor: GitMissionAnchor,
        ledger: CostLedger | None = None,
        recorder: TraceRecorder | None = None,
        max_turns: int = 8,
    ) -> None:
        self._model = model
        self._dispatcher = dispatcher
        self._verifier = verifier
        self._anchor = anchor
        self._ledger = ledger
        self._recorder = recorder
        self._max_turns = max_turns

    async def run_cycle(
        self,
        *,
        ctx: ToolContext,
        mission_id: str,
        cycle_id: str,
        anchor_text: str,
        checks: list[Check] | None = None,
    ) -> CycleOutcome:
        checks = checks or []
        snapshot = await self._anchor.read_situational_awareness()
        if snapshot.is_complete or snapshot.active_item is None:
            return CycleOutcome(
                item_id=None,
                advanced=False,
                verified=False,
                is_complete=True,
                head_sha=snapshot.head_sha,
                tool_calls=0,
                turns=0,
            )

        item = snapshot.active_item
        messages = build_messages(
            anchor_text=anchor_text,
            snapshot=snapshot,
            item=item,
            specs=self._dispatcher.specs(),
        )
        self._emit("cycle_started", mission_id, cycle_id, item_id=item.id)

        tool_calls = 0
        turns = 0
        unparsed = 0
        for turns in range(1, self._max_turns + 1):
            result = await self._model.complete(messages)
            if self._ledger is not None:
                self._ledger.record(
                    cycle_id=cycle_id,
                    usage=result.usage,
                    usd=self._model.estimate_cost_usd(result.usage),
                )
            self._emit(
                "llm_turn",
                mission_id,
                cycle_id,
                model=result.usage.model,
                output_tokens=result.usage.output_tokens,
            )

            action = parse_action(result.text, result.tool_calls)
            if action.done:
                messages.append(ModelMessage(role="assistant", content=result.text))
                break
            if action.tool is None:
                # Ask once more with the format spelled out instead of ending the cycle as if the
                # item were finished; repeated nonsense is capped so we cannot spin forever.
                unparsed += 1
                self._emit("unparsed_reply", mission_id, cycle_id, attempt=unparsed)
                messages.append(ModelMessage(role="assistant", content=result.text))
                messages.append(
                    ModelMessage(
                        role="user",
                        content=(
                            "Your reply could not be parsed. Reply with EXACTLY ONE JSON object: "
                            '{"tool": "<name>", "arguments": {...}} or {"done": true, '
                            '"summary": "..."}'
                        ),
                    )
                )
                if unparsed >= _MAX_UNPARSED_RETRIES:
                    break
                continue

            call = ToolCall(id=f"{cycle_id}-{turns}", name=action.tool, arguments=action.arguments)
            tool_result = await self._dispatcher.dispatch(call, ctx)
            tool_calls += 1
            self._emit("tool_call", mission_id, cycle_id, tool=action.tool, ok=tool_result.ok)
            observation = (tool_result.content or tool_result.error or "")[:_OBSERVATION_CAP]
            messages.append(ModelMessage(role="assistant", content=result.text))
            messages.append(
                ModelMessage(role="user", content=f"OBSERVATION ({action.tool}): {observation}")
            )

        verification = (
            await self._verifier.verify(ctx.session.workdir, checks, ctx.session)
            if checks
            else VerificationResult(all_green=True)
        )
        head = await self._checkpoint(
            cycle_id, item.id, item.description, verification, checks, tool_calls
        )
        self._emit(
            "checkpoint", mission_id, cycle_id, head_sha=head, verified=verification.all_green
        )

        checklist = await self._anchor.read_checklist()
        return CycleOutcome(
            item_id=item.id,
            advanced=True,
            verified=verification.all_green,
            is_complete=checklist.all_done,
            head_sha=head,
            tool_calls=tool_calls,
            turns=turns,
        )

    async def _checkpoint(
        self,
        cycle_id: str,
        item_id: str,
        description: str,
        verification: VerificationResult,
        checks: list[Check],
        tool_calls: int,
    ) -> str:
        checklist = await self._anchor.read_checklist()
        for entry in checklist.items:
            if entry.id == item_id:
                entry.attempts += 1
                if verification.all_green:
                    entry.status = "done"
                    entry.verified_by = [c.name for c in checks] if checks else ["no-checks"]
                else:
                    entry.status = "blocked"
        verb = "complete" if verification.all_green else "attempt"
        return await self._anchor.commit_checkpoint(
            Checkpoint(
                cycle_id=cycle_id,
                progress_summary=(
                    f"# Progress\n\n[{item_id}] {description}: "
                    f"{'verified' if verification.all_green else 'attempted (not yet green)'}\n"
                ),
                checklist=checklist,
                events=[
                    EventRecord(
                        kind="cycle",
                        cycle_id=cycle_id,
                        payload={
                            "item_id": item_id,
                            "verified": verification.all_green,
                            "tool_calls": tool_calls,
                        },
                    )
                ],
                commit_message=f"lra: {verb} {item_id} ({description})",
            )
        )

    def _emit(self, kind: str, mission_id: str, cycle_id: str, **data: object) -> None:
        if self._recorder is not None:
            self._recorder.record(kind, mission_id=mission_id, cycle_id=cycle_id, **data)
