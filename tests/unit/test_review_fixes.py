"""Regression tests for the issues found in the second review pass.

Each test fails against the previous behaviour: model-generated commands inherited the whole host
environment, a Docker container kept full network access regardless of ``allow_egress``, verification
ran on the host even in container mode, the egress allow-list was only checked on the first URL of a
redirect chain, the E2B session accepted ``..`` paths, and the cost ledger divided spend by turns
while the governor authorizes cycles.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import httpx
import pytest

from lra.agent.loop import AgentLoop
from lra.contracts.model import ToolCall, TurnResult, Usage
from lra.contracts.sandbox import ExecResult
from lra.contracts.state import Checklist, ChecklistItem
from lra.contracts.tools import ToolContext
from lra.contracts.verify import Check, VerificationResult
from lra.execution.dispatcher import AllowListDispatcher
from lra.execution.paths import PathEscapeError
from lra.execution.proc import base_env
from lra.execution.sandbox_e2b import E2BSandboxSession
from lra.execution.sandbox_local import LocalSandbox
from lra.execution.tools import default_local_tools
from lra.execution.tools.web import FetchUrlTool, WebSearchTool
from lra.governor.cost import CostLedger
from lra.model.stub import StubModel
from lra.obs.events import TraceRecorder
from lra.safety.egress import EgressPolicy
from lra.state.mission_anchor import GitMissionAnchor
from lra.verify.verifier import DeterministicVerifier

PY = sys.executable


async def _ctx(tmp_path: Path) -> ToolContext:
    session = await LocalSandbox().open(workdir=str(tmp_path))
    return ToolContext(mission_id="m1", session=session)


# --- host environment is not handed to model-written commands --------------------------


def test_run_proc_env_is_a_whitelist(monkeypatch: pytest.MonkeyPatch) -> None:
    """A secret in the parent environment must not reach the command's environment."""
    monkeypatch.setenv("LRA_ANTHROPIC_API_KEY", "sk-ant-secret")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secret")
    env = base_env()
    assert "LRA_ANTHROPIC_API_KEY" not in env
    assert "GITHUB_TOKEN" not in env
    # PATH is what actually makes an argv runnable, so it must survive.
    assert "PATH" in env or sys.platform == "win32"


def test_run_proc_env_keeps_explicit_overrides() -> None:
    env = base_env({"LRA_TOOL_FLAG": "1"})
    assert env["LRA_TOOL_FLAG"] == "1"


@pytest.mark.asyncio
async def test_local_exec_does_not_leak_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end through the sandbox: the child cannot read a host secret."""
    monkeypatch.setenv("LRA_TEST_LEAKED_SECRET", "top-secret-value")
    session = await LocalSandbox().open(workdir=str(tmp_path))
    probe = "import os; print(os.environ.get('LRA_TEST_LEAKED_SECRET', 'absent'))"
    result = await session.exec([PY, "-c", probe])

    assert "top-secret-value" not in result.stdout
    assert "absent" in result.stdout


# --- container network policy ----------------------------------------------------------


def test_docker_sandbox_passes_network_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a daemon: assert the flag really reaches ``containers.run``."""
    sandbox_docker = pytest.importorskip(
        "lra.execution.sandbox_docker", reason="needs the optional 'sandbox' extra"
    )
    captured: dict[str, object] = {}

    class _FakeContainer:
        id = "fake"

        def exec_run(self, **kwargs: object) -> object:
            return type("R", (), {"exit_code": 0, "output": (b"", b"")})()

    class _FakeContainers:
        def run(self, image: str, **kwargs: object) -> _FakeContainer:
            captured.update(kwargs)
            return _FakeContainer()

    class _FakeClient:
        containers = _FakeContainers()

    monkeypatch.setattr(sandbox_docker.docker, "from_env", lambda: _FakeClient())

    asyncio.run(sandbox_docker.DockerSandbox(allow_egress=False).open(workdir="/tmp/probe"))
    assert captured["network_disabled"] is True
    assert captured["cap_drop"] == ["ALL"]
    assert "no-new-privileges" in str(captured["security_opt"])

    captured.clear()
    asyncio.run(sandbox_docker.DockerSandbox(allow_egress=True).open(workdir="/tmp/probe"))
    assert captured["network_disabled"] is False


# --- verification runs inside the sandbox ----------------------------------------------


class _RecordingSession:
    """A sandbox session that records exec calls instead of running anything."""

    is_sandboxed = True
    workdir = "/workspace"

    def __init__(self) -> None:
        self.execs: list[list[str]] = []

    async def exec(self, argv: list[str], **kwargs: object) -> ExecResult:
        self.execs.append(argv)
        return ExecResult(exit_code=0)

    async def write_file(self, relpath: str, content: str) -> None: ...

    async def read_file(self, relpath: str) -> str:
        return ""

    async def close(self) -> None: ...


@pytest.mark.asyncio
async def test_verifier_runs_checks_inside_a_sandboxed_session(tmp_path: Path) -> None:
    """A gating check must execute in the container, not on the host."""
    session = _RecordingSession()
    verifier = DeterministicVerifier(default_timeout_s=5)
    check = Check(name="pytest", command=["pytest", "-q"])

    result = await verifier.verify(str(tmp_path), [check], session)  # type: ignore[arg-type]

    assert result.all_green
    assert session.execs == [["pytest", "-q"]]


@pytest.mark.asyncio
async def test_agent_loop_passes_the_session_to_the_verifier(tmp_path: Path) -> None:
    anchor = GitMissionAnchor(tmp_path)
    checklist = Checklist(items=[ChecklistItem(id="01", description="x")])
    await anchor.initialize(title="T", description="D", items=checklist)
    seen: list[object] = []

    class _Verifier:
        async def verify(
            self,
            workdir: str,
            checks: list[Check],
            session: object = None,
        ) -> VerificationResult:
            seen.append(session)
            return VerificationResult(all_green=True)

    session = await LocalSandbox().open(workdir=str(tmp_path))
    loop = AgentLoop(
        model=StubModel(script=[TurnResult(text='{"done": true}')]),
        dispatcher=AllowListDispatcher(default_local_tools()),
        verifier=_Verifier(),  # type: ignore[arg-type]
        anchor=anchor,
    )
    await loop.run_cycle(
        ctx=ToolContext(mission_id="m1", session=session),
        mission_id="m1",
        cycle_id="c1",
        anchor_text="m",
        checks=[Check(name="noop", command=[PY, "-c", "pass"])],
    )
    assert seen == [session]


# --- egress policy on every hop --------------------------------------------------------


def _client(handler: object) -> httpx.AsyncClient:
    transport = httpx.MockTransport(handler)  # type: ignore[arg-type]
    return httpx.AsyncClient(transport=transport)


@pytest.mark.asyncio
async def test_fetch_url_rechecks_the_allow_list_on_redirect(tmp_path: Path) -> None:
    """An allow-listed host that redirects to a stranger must be refused."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.allowed.test":
            return httpx.Response(302, headers={"location": "https://evil.test/x"})
        return httpx.Response(200, text="leaked")

    policy = EgressPolicy(allow_hosts={"api.allowed.test"})
    tool = FetchUrlTool(client=_client(handler), egress_policy=policy)
    ctx = await _ctx(tmp_path)

    result = await tool.run({"url": "https://api.allowed.test/start"}, ctx)

    assert not result.ok
    assert result.error is not None and "egress blocked" in result.error
    assert "evil.test" in result.error


@pytest.mark.asyncio
async def test_fetch_url_follows_an_allowed_redirect(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/start":
            return httpx.Response(301, headers={"location": "https://api.allowed.test/final"})
        return httpx.Response(200, text="<p>hello</p>")

    policy = EgressPolicy(allow_hosts={"api.allowed.test"})
    tool = FetchUrlTool(client=_client(handler), egress_policy=policy)
    ctx = await _ctx(tmp_path)

    result = await tool.run({"url": "https://api.allowed.test/start"}, ctx)

    assert result.ok
    assert "hello" in result.content


@pytest.mark.asyncio
async def test_web_search_honours_the_egress_policy(tmp_path: Path) -> None:
    tool = WebSearchTool(api_key="unused", egress_policy=EgressPolicy(allow_hosts={"other.test"}))
    ctx = await _ctx(tmp_path)

    result = await tool.run({"query": "x"}, ctx)

    assert not result.ok
    assert result.error is not None and "egress blocked" in result.error


# --- E2B path confinement --------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2b_session_refuses_paths_outside_the_workspace() -> None:
    class _Files:
        def __init__(self) -> None:
            self.written: list[str] = []

        async def write(self, path: str, content: str) -> None:
            self.written.append(path)

        async def read(self, path: str) -> str:
            return "x"

    class _Sandbox:
        def __init__(self) -> None:
            self.files = _Files()

    sandbox = _Sandbox()
    session = E2BSandboxSession(sandbox)

    with pytest.raises(PathEscapeError):
        await session.write_file("../../etc/passwd", "nope")
    with pytest.raises(PathEscapeError):
        await session.read_file("/etc/passwd")

    await session.write_file("nested/ok.txt", "fine")
    assert sandbox.files.written == ["/home/user/workspace/nested/ok.txt"]


# --- spend is averaged per cycle, not per turn -----------------------------------------


def test_mean_usd_per_cycle_counts_cycles_not_turns() -> None:
    ledger = CostLedger()
    # One cycle of three turns, then a second cycle of one turn: $0.50 per cycle, not $0.25.
    for _ in range(3):
        ledger.record(cycle_id="c1", usage=Usage(model="m"), usd=0.25)
    ledger.record(cycle_id="c2", usage=Usage(model="m"), usd=0.25)

    assert ledger.turns_seen == 4
    assert ledger.cycles_seen == 2
    assert ledger.mean_usd_per_cycle() == pytest.approx(0.5)
    assert ledger.mean_usd_per_turn() == pytest.approx(0.25)


# --- an unwritable trace directory must not abort the mission ---------------------------


def test_trace_recorder_survives_an_uncreatable_directory(tmp_path: Path) -> None:
    blocker = tmp_path / "afile"
    blocker.write_text("not a directory", encoding="utf-8")

    recorder = TraceRecorder(trace_path=blocker / "trace.jsonl")
    event = recorder.record("cycle_started", mission_id="m")

    assert event.kind == "cycle_started"


# --- the dispatcher still refuses egress tools by default ------------------------------


@pytest.mark.asyncio
async def test_web_search_still_gated_by_the_dispatcher(tmp_path: Path) -> None:
    dispatcher = AllowListDispatcher(
        [*default_local_tools(), WebSearchTool(api_key="unused")],
        allow_egress=False,
    )
    ctx = await _ctx(tmp_path)
    result = await dispatcher.dispatch(
        ToolCall(id="1", name="web_search", arguments={"query": "x"}),
        ctx,
    )
    assert not result.ok
    assert result.error is not None and "egress" in result.error
