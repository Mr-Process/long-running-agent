"""``LocalSandbox`` — runs commands directly on the host in a working directory.

For development, CI, and the offline/$0 path. NOT isolated (no container/VM), so it must only run
trusted code; the Docker and E2B sandboxes (added next) provide real isolation behind the same
``Sandbox`` interface. Snapshots here are cheap: the current git HEAD of the workdir, which is the
restore point (the workdir is a git repo — the mission anchor lives in it).
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from lra.contracts.sandbox import ExecResult, Sandbox, SandboxSession, Snapshot
from lra.execution.paths import resolve_within
from lra.execution.proc import run_proc
from lra.state import git_ops


class LocalSandboxSession(SandboxSession):
    """A host-local working directory."""

    def __init__(self, workdir: str) -> None:
        self.workdir = workdir

    async def exec(
        self,
        argv: list[str],
        *,
        timeout_s: int = 600,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        return await run_proc(argv, cwd=cwd or self.workdir, timeout_s=timeout_s, env=env)

    async def write_file(self, relpath: str, content: str) -> None:
        def _write() -> None:
            path = resolve_within(self.workdir, relpath)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")

        await asyncio.to_thread(_write)

    async def read_file(self, relpath: str) -> str:
        def _read() -> str:
            return resolve_within(self.workdir, relpath).read_text(encoding="utf-8")

        return await asyncio.to_thread(_read)

    async def close(self) -> None:
        return None


class LocalSandbox(Sandbox):
    """Opens host-local sessions."""

    def __init__(self) -> None:
        self.name = "local"

    async def open(self, *, workdir: str, snapshot_id: str | None = None) -> SandboxSession:
        await asyncio.to_thread(lambda: Path(workdir).mkdir(parents=True, exist_ok=True))
        # snapshot_id (a git sha) is honoured by the caller via git checkout; nothing to mount here.
        return LocalSandboxSession(workdir)

    async def snapshot(self, session: SandboxSession) -> Snapshot:
        sha = await asyncio.to_thread(git_ops.head_sha, session.workdir)
        return Snapshot(snapshot_id=sha or "no-commit", kind="local")
