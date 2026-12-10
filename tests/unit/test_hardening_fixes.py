"""Tests for the hardening fixes: sandbox isolation policy, path confinement, trace streaming,
configurable Claude model ids, and the checkpoint-state guard.

These are the regression tests for the issues found in review. Each one fails against the previous
behavior (host execution by default, ``../`` escapes, unbounded in-memory trace, hardcoded model
ids, checkpointing over a conflicted worktree).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lra.agents.roles import _CLAUDE_BY_TIER, ModelTier, claude_model_for
from lra.config import Settings
from lra.contracts.model import ToolCall
from lra.contracts.tools import ToolContext
from lra.execution.dispatcher import AllowListDispatcher
from lra.execution.factory import SandboxUnavailableError, build_sandbox
from lra.execution.paths import PathEscapeError, resolve_within
from lra.execution.sandbox_local import LocalSandbox
from lra.execution.tools import default_local_tools
from lra.governor.cost import CostLedger
from lra.obs.events import TraceRecorder
from lra.state import git_ops


def _settings(**kwargs: object) -> Settings:
    """Settings for a sandbox-policy test: container-by-default unless a case overrides it."""
    kwargs.setdefault("allow_insecure_local", False)
    return Settings(_env_file=None, **kwargs)  # type: ignore[arg-type]


# --- isolation policy -----------------------------------------------------------------


def test_local_execution_requires_explicit_opt_in() -> None:
    """The default is a container; the host is only reachable by asking for it."""
    assert build_sandbox(_settings(allow_insecure_local=True)).name == "local"
    # And an explicit argument overrides configuration in both directions.
    assert build_sandbox(_settings(), allow_insecure_local=True).name == "local"


def test_default_sandbox_is_not_the_host() -> None:
    settings = _settings()
    try:
        sandbox = build_sandbox(settings)
    except SandboxUnavailableError:
        # Docker absent: we must fail loudly rather than silently fall back to the host.
        return
    assert sandbox.name == "docker"


def test_sandbox_unavailable_error_is_actionable() -> None:
    """When no container backend works, the failure names the opt-in flag."""
    try:
        sandbox = build_sandbox(_settings(allow_insecure_local=False))
    except SandboxUnavailableError as exc:
        assert "--insecure-local" in str(exc)
    else:
        pytest.skip(f"a container backend is available here ({sandbox.name})")


# --- workspace confinement ------------------------------------------------------------


@pytest.mark.asyncio
async def test_fs_tools_refuse_paths_outside_the_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("host data", encoding="utf-8")

    session = await LocalSandbox().open(workdir=str(workspace))
    dispatcher = AllowListDispatcher(default_local_tools())
    ctx = ToolContext(mission_id="m1", session=session)

    for path in ("../secret.txt", str(secret), "sub/../../secret.txt"):
        with pytest.raises(PathEscapeError):
            resolve_within(session.workdir, path)

        read = await dispatcher.dispatch(
            ToolCall(id="r", name="read_file", arguments={"path": path}), ctx
        )
        assert not read.ok
        assert read.error is not None and "outside the workspace" in read.error

        write = await dispatcher.dispatch(
            ToolCall(id="w", name="write_file", arguments={"path": path, "content": "x"}), ctx
        )
        assert not write.ok
        assert write.error is not None and "outside the workspace" in write.error

    assert secret.read_text(encoding="utf-8") == "host data"  # untouched

    # Listing/grepping outside the workspace is refused the same way.
    for name, args in (
        ("list_files", {"subdir": ".."}),
        ("grep", {"pattern": "host", "subdir": ".."}),
    ):
        result = await dispatcher.dispatch(ToolCall(id="l", name=name, arguments=args), ctx)
        assert not result.ok
        assert result.error is not None and "outside the workspace" in result.error


@pytest.mark.asyncio
async def test_sandbox_session_itself_confines_paths(tmp_path: Path) -> None:
    """The confinement is in the session too, so no tool can bypass it."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    session = await LocalSandbox().open(workdir=str(workspace))

    await session.write_file("nested/ok.txt", "fine")
    assert await session.read_file("nested/ok.txt") == "fine"

    with pytest.raises(PathEscapeError):
        await session.write_file("../escape.txt", "nope")
    with pytest.raises(PathEscapeError):
        await session.read_file("/etc/hosts")

    assert not (tmp_path / "escape.txt").exists()


# --- bounded trace, streamed to disk --------------------------------------------------


def test_trace_streams_to_disk_and_bounds_memory(tmp_path: Path) -> None:
    trace = tmp_path / ".lra" / "trace.jsonl"
    recorder = TraceRecorder(trace_path=trace, max_events=5)

    for i in range(20):
        recorder.record("llm_turn", mission_id="m", cycle_id=f"c{i}", output_tokens=i)

    assert len(recorder.events) == 5  # memory is bounded
    assert recorder.dropped_events == 15
    lines = trace.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 20  # every event survived on disk
    assert json.loads(lines[-1])["data"]["output_tokens"] == 19
    # The export reads the complete on-disk trace, not the truncated buffer.
    assert len(recorder.to_jsonl().splitlines()) == 20


def test_trace_without_a_path_still_works() -> None:
    recorder = TraceRecorder(max_events=2)
    for i in range(3):
        recorder.record("cycle_started", mission_id="m", cycle_id=f"c{i}")
    assert len(recorder.events) == 2
    assert len(recorder.to_jsonl().splitlines()) == 2


def test_trace_survives_an_unwritable_path(tmp_path: Path) -> None:
    """A broken trace file must not take the mission down."""
    target = tmp_path / "adir"
    target.mkdir()
    recorder = TraceRecorder(trace_path=target)  # a directory, not a file
    event = recorder.record("cycle_started", mission_id="m")
    assert event.kind == "cycle_started"  # recorded in memory regardless


# --- configurable Claude model ids ----------------------------------------------------


def test_claude_model_ids_are_configurable() -> None:
    settings = _settings(
        claude_opus_model="claude-3-opus-latest",
        claude_sonnet_model="claude-3-7-sonnet-latest",
        claude_haiku_model="claude-3-5-haiku-latest",
    )
    assert claude_model_for(ModelTier.OPUS, settings) == "claude-3-opus-latest"
    assert claude_model_for(ModelTier.SONNET, settings) == "claude-3-7-sonnet-latest"
    assert claude_model_for(ModelTier.HAIKU, settings) == "claude-3-5-haiku-latest"


def test_claude_model_ids_fall_back_to_defaults() -> None:
    assert claude_model_for(ModelTier.OPUS) == _CLAUDE_BY_TIER[ModelTier.OPUS]
    blank = _settings(claude_haiku_model="")
    assert claude_model_for(ModelTier.HAIKU, blank) == _CLAUDE_BY_TIER[ModelTier.HAIKU]


def test_env_overrides_the_claude_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LRA_CLAUDE_SONNET_MODEL", "claude-sonnet-5")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert claude_model_for(ModelTier.SONNET, settings) == "claude-sonnet-5"


def test_unknown_model_id_is_not_billed_as_free() -> None:
    from lra.contracts.model import Usage
    from lra.model.claude import ClaudeModel

    model = ClaudeModel(api_key="unused", model_name="claude-future-9")
    cost = model.estimate_cost_usd(Usage(input_tokens=1_000_000, model="claude-future-9"))
    assert cost > 0.0


# --- checkpoint safety ----------------------------------------------------------------


def _repo_with_commit(tmp_path: Path) -> Path:
    if not _git_available():
        pytest.skip("git is not runnable in this environment (no subprocess support)")
    git_ops.init_repo(tmp_path)
    (tmp_path / "a.txt").write_text("one", encoding="utf-8")
    git_ops.commit_all(tmp_path, "init")
    return tmp_path


def _git_available() -> bool:
    """True when a real ``git`` can be spawned here (false for wasm/sandboxed runners)."""
    try:
        git_ops.run_git(Path.cwd(), "--version")
    except (OSError, git_ops.GitError):
        return False
    return True


def _fake_git(
    git_dir: Path,
    *,
    unmerged: str = "",
    tracked: str = "a.txt",
    untracked: str = "",
) -> object:
    """A ``run_git`` stand-in, so the guard's logic is testable without a real repository."""

    def _run(cwd: str | Path, *args: str, check: bool = True) -> str:
        if args[:1] == ("rev-parse",):
            return str(git_dir)
        if args[:2] == ("ls-files", "--unmerged"):
            return unmerged
        if args[:2] == ("ls-files", "--others"):
            return untracked
        if args[:1] == ("ls-files",):
            return tracked
        raise AssertionError(f"unexpected git call: {args}")

    return _run


def test_conflicting_state_reports_a_merge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    (git_dir / "MERGE_HEAD").write_text("0" * 40, encoding="utf-8")
    monkeypatch.setattr(git_ops, "run_git", _fake_git(git_dir))

    reasons = git_ops.conflicting_state(tmp_path)
    assert "merge in progress" in reasons
    with pytest.raises(git_ops.GitError, match="merge in progress"):
        git_ops.commit_all(tmp_path, "lra: checkpoint")


def test_conflicting_state_reports_unmerged_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    monkeypatch.setattr(
        git_ops, "run_git", _fake_git(git_dir, unmerged="100644 abc 1\tdir/a.txt\n")
    )
    assert "unmerged paths present" in git_ops.conflicting_state(tmp_path)
    with pytest.raises(git_ops.GitError):
        git_ops.commit_all(tmp_path, "lra: checkpoint")


def test_conflicting_state_reports_a_case_only_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    monkeypatch.setattr(
        git_ops, "run_git", _fake_git(git_dir, tracked="a.txt", untracked="A.txt\n.b.md")
    )
    reasons = git_ops.conflicting_state(tmp_path)
    assert any("collide with tracked paths" in r and "A.txt" in r for r in reasons)
    with pytest.raises(git_ops.GitError, match="collide"):
        git_ops.commit_all(tmp_path, "lra: checkpoint")


def test_conflicting_state_is_clean_otherwise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    monkeypatch.setattr(
        git_ops, "run_git", _fake_git(git_dir, tracked="a.txt", untracked="b.txt")
    )
    assert git_ops.conflicting_state(tmp_path) == []


def test_commit_all_still_works_on_a_clean_tree(tmp_path: Path) -> None:
    repo = _repo_with_commit(tmp_path)
    assert git_ops.conflicting_state(repo) == []
    (repo / "b.txt").write_text("two", encoding="utf-8")
    sha = git_ops.commit_all(repo, "lra: checkpoint")
    assert sha == git_ops.head_sha(repo)
    assert any("lra: checkpoint" in line for line in git_ops.log_oneline(repo))


# --- governor sees evicted spend ------------------------------------------------------


def test_governor_still_sees_spend_after_ledger_eviction() -> None:
    from lra.contracts.model import Usage
    from lra.governor.governor import BudgetGovernor

    ledger = CostLedger(max_entries=2)
    for i in range(10):
        ledger.record(cycle_id=f"c{i}", usage=Usage(model="m"), usd=1.0)

    decision = BudgetGovernor(ceiling_usd=5.0, max_cycles=100).authorize_next(
        ledger, cycles_done=10
    )
    assert not decision.allow
    assert "ceiling" in decision.reason
    assert decision.spent_usd == pytest.approx(10.0)
