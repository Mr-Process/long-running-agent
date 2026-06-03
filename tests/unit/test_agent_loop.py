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

    assert parse_action("I am finished.", []).done  # plain prose => done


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
