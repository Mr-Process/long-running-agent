"""Integration test for the agent loop (model + tools + sandbox + verifier + anchor).

Uses a scripted StubModel emitting JSON actions, so it's deterministic and offline — but it
exercises the REAL tool dispatch, real file writes in the sandbox, the real deterministic
verifier, and a real git checkpoint.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from lra.agent.loop import AgentLoop, parse_action
from lra.contracts.model import ToolCall, TurnResult
from lra.contracts.sandbox import SandboxSession
from lra.contracts.state import Checklist, ChecklistItem
from lra.contracts.tools import ToolContext
from lra.contracts.verify import Check
from lra.execution.dispatcher import AllowListDispatcher
from lra.execution.sandbox_local import LocalSandbox
from lra.execution.tools import default_local_tools
from lra.governor.cost import CostLedger
from lra.model.stub import StubModel
from lra.state import git_ops
from lra.state.mission_anchor import GitMissionAnchor
from lra.verify.verifier import DeterministicVerifier

PY = sys.executable


async def _setup(tmp_path: Path, items: Checklist) -> tuple[GitMissionAnchor, SandboxSession]:
    anchor = GitMissionAnchor(tmp_path)
    await anchor.initialize(title="T", description="D", items=items)
    session = await LocalSandbox().open(workdir=str(tmp_path))
    return anchor, session


def test_parse_action_variants() -> None:
    tool = parse_action('{"tool": "read_file", "arguments": {"path": "x"}}', [])
    assert tool.tool == "read_file"
    assert tool.arguments == {"path": "x"}
    assert not tool.done

    done = parse_action('{"done": true, "summary": "ok"}', [])
    assert done.done
    assert done.summary == "ok"

    native = parse_action("ignored", [ToolCall(id="1", name="grep", arguments={"pattern": "x"})])
    assert native.tool == "grep"
    assert native.arguments == {"pattern": "x"}

    # Plain prose is NOT a completion signal: a truncated or malformed reply must not be able to
    # end a cycle as if the item were finished.
    prose = parse_action("I am finished.", [])
    assert not prose.done
    assert prose.tool is None
    assert "unparseable" in prose.summary

    # A second object later in the reply, or prose around it, no longer breaks extraction.
    noisy = parse_action(
        'Thinking {not json} first.\n{"tool": "read_file", "arguments": {"path": "x"}}\n{',
        [],
    )
    assert noisy.tool == "read_file"
    assert noisy.arguments == {"path": "x"}

    # Braces inside a JSON string value must not terminate the object early.
    nested = parse_action(
        '{"tool": "write_file", "arguments": {"path": "x", "content": "a } b { c"}}', []
    )
    assert nested.tool == "write_file"
    assert nested.arguments == {"path": "x", "content": "a } b { c"}

    # A truncated payload (no closing brace) is unusable and must not read as completion.
    truncated = parse_action('{"tool": "write_file", "arguments": {"path": "x"', [])
    assert not truncated.done
    assert truncated.tool is None

    # A well-formed object without tool/done is not completion either.
    neither = parse_action('{"summary": "nothing here"}', [])
    assert not neither.done


@pytest.mark.asyncio
async def test_agent_loop_uses_tool_then_completes(tmp_path: Path) -> None:
    anchor, session = await _setup(
        tmp_path, Checklist(items=[ChecklistItem(id="01", description="write a file")])
    )
    model = StubModel(
        script=[
            TurnResult(
                text='{"tool": "write_file", "arguments": {"path": "out.txt", "content": "hello"}}'
            ),
            TurnResult(text='{"done": true, "summary": "wrote out.txt"}'),
        ]
    )
    loop = AgentLoop(
        model=model,
        dispatcher=AllowListDispatcher(default_local_tools()),
        verifier=DeterministicVerifier(),
        anchor=anchor,
    )
    outcome = await loop.run_cycle(
        ctx=ToolContext(mission_id="m1", session=session),
        mission_id="m1",
        cycle_id="c1",
        anchor_text="Mission: write a file.",
    )

    assert outcome.advanced
    assert outcome.verified  # no checks => vacuously green
    assert outcome.is_complete  # the only item is now done
    assert outcome.tool_calls == 1
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "hello"
    assert any("lra: complete 01" in line for line in git_ops.log_oneline(tmp_path))


@pytest.mark.asyncio
async def test_agent_loop_retries_an_unparseable_reply_then_acts(tmp_path: Path) -> None:
    """A truncated reply must be re-prompted, not silently treated as completion."""
    anchor, session = await _setup(
        tmp_path, Checklist(items=[ChecklistItem(id="01", description="write a file")])
    )
    ledger = CostLedger()
    model = StubModel(
        script=[
            TurnResult(text='{"tool": "write_file", "arguments": {"path": "out.txt"'),
            TurnResult(
                text='{"tool": "write_file", "arguments": {"path": "out.txt", "content": "v"}}'
            ),
            TurnResult(text='{"done": true, "summary": "wrote it"}'),
        ]
    )
    loop = AgentLoop(
        model=model,
        dispatcher=AllowListDispatcher(default_local_tools()),
        verifier=DeterministicVerifier(),
        anchor=anchor,
        ledger=ledger,
    )
    outcome = await loop.run_cycle(
        ctx=ToolContext(mission_id="m1", session=session),
        mission_id="m1",
        cycle_id="c1",
        anchor_text="Mission: write a file.",
    )

    assert outcome.tool_calls == 1  # the bad turn was retried, not accepted as done
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "v"
    assert outcome.is_complete
    assert ledger.total_usd == 0.0  # stub is genuinely free
    assert len(ledger.entries) == 3


@pytest.mark.asyncio
async def test_agent_loop_stops_after_repeated_unparseable_replies(tmp_path: Path) -> None:
    """Nonsense replies stay unverified instead of marking the item done."""
    anchor, session = await _setup(
        tmp_path, Checklist(items=[ChecklistItem(id="01", description="x")])
    )
    model = StubModel(script=[TurnResult(text="still thinking out loud") for _ in range(4)])
    loop = AgentLoop(
        model=model,
        dispatcher=AllowListDispatcher(default_local_tools()),
        verifier=DeterministicVerifier(),
        anchor=anchor,
    )
    outcome = await loop.run_cycle(
        ctx=ToolContext(mission_id="m1", session=session),
        mission_id="m1",
        cycle_id="c1",
        anchor_text="m",
        checks=[Check(name="fail", command=[PY, "-c", "import sys; sys.exit(1)"])],
    )

    assert not outcome.verified
    assert not outcome.is_complete
    assert outcome.tool_calls == 0
    # The item is blocked, not silently marked done.
    assert any("lra: attempt 01" in line for line in git_ops.log_oneline(tmp_path))


@pytest.mark.asyncio
async def test_agent_loop_blocks_on_failed_verification(tmp_path: Path) -> None:
    anchor, session = await _setup(
        tmp_path, Checklist(items=[ChecklistItem(id="01", description="x")])
    )
    model = StubModel(script=[TurnResult(text='{"done": true}')])
    loop = AgentLoop(
        model=model,
        dispatcher=AllowListDispatcher(default_local_tools()),
        verifier=DeterministicVerifier(default_timeout_s=60),
        anchor=anchor,
    )
    outcome = await loop.run_cycle(
        ctx=ToolContext(mission_id="m1", session=session),
        mission_id="m1",
        cycle_id="c1",
        anchor_text="m",
        checks=[Check(name="fail", command=[PY, "-c", "import sys; sys.exit(1)"])],
    )

    assert outcome.advanced
    assert not outcome.verified  # the gating check failed
    assert not outcome.is_complete  # item is blocked, not done
    assert any("lra: attempt 01" in line for line in git_ops.log_oneline(tmp_path))
