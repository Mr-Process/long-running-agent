"""Tests for the tool dispatcher safety gates + real fs tools (through the dispatcher).

Proves the gates are enforced in code (not prompt): default-deny egress, allow-list, mutating
policy, arg validation — and that a real write→read round-trips through the sandbox.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lra.contracts.model import ToolCall
from lra.contracts.tools import ToolContext
from lra.execution.dispatcher import AllowListDispatcher
from lra.execution.sandbox_local import LocalSandbox
from lra.execution.tools import default_local_tools
from lra.execution.tools.web import WebSearchTool


async def _ctx(tmp_path: Path) -> ToolContext:
    session = await LocalSandbox().open(workdir=str(tmp_path))
    return ToolContext(mission_id="m1", session=session)


@pytest.mark.asyncio
async def test_write_then_read_round_trips(tmp_path: Path) -> None:
    dispatcher = AllowListDispatcher(default_local_tools())
    ctx = await _ctx(tmp_path)

    wrote = await dispatcher.dispatch(
        ToolCall(id="1", name="write_file", arguments={"path": "a/b.txt", "content": "hello"}), ctx
    )
    assert wrote.ok

    read = await dispatcher.dispatch(
        ToolCall(id="2", name="read_file", arguments={"path": "a/b.txt"}), ctx
    )
    assert read.ok
    assert read.content == "hello"


@pytest.mark.asyncio
async def test_egress_is_default_denied(tmp_path: Path) -> None:
    # Web search is egress=True; with default policy it must be blocked BEFORE any network call.
    dispatcher = AllowListDispatcher([*default_local_tools(), WebSearchTool(api_key="unused")])
    ctx = await _ctx(tmp_path)

    result = await dispatcher.dispatch(
        ToolCall(id="3", name="web_search", arguments={"query": "anything"}), ctx
    )
    assert not result.ok
    assert result.error is not None
    assert "egress" in result.error


@pytest.mark.asyncio
async def test_egress_allowed_when_enabled(tmp_path: Path) -> None:
    dispatcher = AllowListDispatcher(
        [*default_local_tools(), WebSearchTool(api_key="unused")], allow_egress=True
    )
    ctx = await _ctx(tmp_path)
    # Permitted now, so it reaches the tool; the spec is advertised.
    assert any(spec.name == "web_search" for spec in dispatcher.specs())


@pytest.mark.asyncio
async def test_unknown_tool_and_missing_args(tmp_path: Path) -> None:
    dispatcher = AllowListDispatcher(default_local_tools())
    ctx = await _ctx(tmp_path)

    unknown = await dispatcher.dispatch(ToolCall(id="4", name="nope", arguments={}), ctx)
    assert not unknown.ok
    assert unknown.error is not None and "unknown tool" in unknown.error

    missing = await dispatcher.dispatch(ToolCall(id="5", name="read_file", arguments={}), ctx)
    assert not missing.ok
    assert missing.error is not None and "missing required" in missing.error


@pytest.mark.asyncio
async def test_allow_list_and_mutating_policy(tmp_path: Path) -> None:
    # Only read_file allowed; write_file (mutating) excluded from the allow-list.
    dispatcher = AllowListDispatcher(default_local_tools(), allow={"read_file"})
    ctx = await _ctx(tmp_path)

    blocked = await dispatcher.dispatch(
        ToolCall(id="6", name="write_file", arguments={"path": "x", "content": "y"}), ctx
    )
    assert not blocked.ok
    assert blocked.error is not None and "not allowed" in blocked.error

    # And with mutating disabled, even an allow-listed mutating tool is refused.
    no_mutate = AllowListDispatcher(default_local_tools(), allow_mutating=False)
    blocked2 = await no_mutate.dispatch(
        ToolCall(id="7", name="write_file", arguments={"path": "x", "content": "y"}), ctx
    )
    assert not blocked2.ok
    assert blocked2.error is not None and "mutating" in blocked2.error
