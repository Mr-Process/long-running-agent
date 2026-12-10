"""E2B (Firecracker microVM) sandbox adapter — strongest isolation + pause/resume snapshots.

Behind the same ``Sandbox`` interface as Local/Docker, so the agent loop is unchanged. Pause
returns a snapshot id the durable workflow stores; resume recreates the exact workspace, enabling
hours/days-long persistence and fast recovery. Requires the ``sandbox`` extra (``e2b``) + an E2B
API key. Untested in CI (needs the E2B service); approximate against the e2b async API.
"""

from __future__ import annotations

import shlex

from lra.contracts.sandbox import ExecResult, Sandbox, SandboxSession, Snapshot
from lra.execution.paths import resolve_within

_WORKDIR = "/home/user/workspace"


class E2BSandboxSession(SandboxSession):
    # Marker: verification must run inside the microVM, not on the host.
    is_sandboxed = True

    def __init__(self, sandbox: object, workdir: str = _WORKDIR) -> None:
        self._sbx = sandbox
        self.workdir = workdir

    async def exec(
        self,
        argv: list[str],
        *,
        timeout_s: int = 600,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        command = " ".join(shlex.quote(token) for token in argv)
        result = await self._sbx.commands.run(  # type: ignore[attr-defined]
            command, cwd=cwd or self.workdir, timeout=timeout_s, envs=env or {}
        )
        return ExecResult(
            exit_code=int(getattr(result, "exit_code", 0) or 0),
            stdout=str(getattr(result, "stdout", "") or ""),
            stderr=str(getattr(result, "stderr", "") or ""),
        )

    async def write_file(self, relpath: str, content: str) -> None:
        target = resolve_within(self.workdir, relpath).as_posix()
        await self._sbx.files.write(target, content)  # type: ignore[attr-defined]

    async def read_file(self, relpath: str) -> str:
        target = resolve_within(self.workdir, relpath).as_posix()
        data = await self._sbx.files.read(target)  # type: ignore[attr-defined]
        return str(data)

    async def close(self) -> None:
        await self._sbx.kill()  # type: ignore[attr-defined]


class E2BSandbox(Sandbox):
    def __init__(self, template: str = "base") -> None:
        self.name = "e2b"
        self._template = template

    async def open(self, *, workdir: str, snapshot_id: str | None = None) -> SandboxSession:
        from e2b_code_interpreter import AsyncSandbox

        if snapshot_id:
            sandbox = await AsyncSandbox.resume(snapshot_id)
        else:
            sandbox = await AsyncSandbox.create(self._template)
            await sandbox.commands.run(f"mkdir -p {_WORKDIR}")
        return E2BSandboxSession(sandbox)

    async def snapshot(self, session: SandboxSession) -> Snapshot:
        assert isinstance(session, E2BSandboxSession)
        snapshot_id = await session._sbx.pause()  # type: ignore[attr-defined]
        return Snapshot(snapshot_id=str(snapshot_id), kind="e2b")
