"""Docker sandbox — real isolation behind the same ``Sandbox`` interface.

Runs commands inside a container (default ``python:3.12-slim``) with a dedicated ``/workspace``.
Snapshots commit the container to an image, whose id is stored in the durable workflow for
recovery/branching. Requires the ``sandbox`` extra (``docker``). Untested in CI (needs a Docker
daemon); the contract matches ``LocalSandbox`` so the agent loop is unchanged.
"""

from __future__ import annotations

import asyncio
import io
import os
import tarfile
from pathlib import PurePosixPath

import docker
from docker.models.containers import Container

from lra.contracts.sandbox import ExecResult, Sandbox, SandboxSession, Snapshot

_WORKDIR = "/workspace"


def _container_path(relpath: str) -> PurePosixPath:
    """Resolve a model-supplied path inside the container workspace, refusing escapes."""
    candidate = PurePosixPath(relpath)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"path {relpath!r} is outside the workspace root")
    return PurePosixPath(_WORKDIR) / candidate


class DockerSandboxSession(SandboxSession):
    # Marker: verification must run inside this container, not on the host (see lra.verify).
    is_sandboxed = True

    def __init__(self, container: Container, workdir: str = _WORKDIR) -> None:
        self._container = container
        self.workdir = workdir

    async def exec(
        self,
        argv: list[str],
        *,
        timeout_s: int = 600,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        def _run() -> ExecResult:
            result = self._container.exec_run(
                cmd=argv, workdir=cwd or self.workdir, environment=env or {}, demux=True
            )
            stdout_b, stderr_b = (
                result.output if isinstance(result.output, tuple) else (result.output, b"")
            )
            return ExecResult(
                exit_code=int(result.exit_code or 0),
                stdout=(stdout_b or b"").decode("utf-8", errors="replace"),
                stderr=(stderr_b or b"").decode("utf-8", errors="replace"),
            )

        try:
            return await asyncio.wait_for(asyncio.to_thread(_run), timeout=timeout_s)
        except TimeoutError:
            # The docker client call is blocking in a thread and cannot be cancelled, so kill the
            # in-container process explicitly; otherwise it runs on unbounded after we report it.
            await asyncio.to_thread(self._kill_stragglers)
            return ExecResult(exit_code=-1, stdout="", stderr="[timed out]", timed_out=True)

    def _kill_stragglers(self) -> None:
        """Kill whatever is still running in the container after a timed-out exec.

        A restart is the only reliable way to stop a blocked exec: the docker client call runs in a
        thread that cannot be cancelled, so signalling one pid would leave children running.
        """
        try:
            self._container.restart(timeout=1)
        except Exception:  # pragma: no cover - best effort, container may be gone
            pass

    async def write_file(self, relpath: str, content: str) -> None:
        def _write() -> None:
            data = content.encode("utf-8")
            target = _container_path(relpath)
            info = tarfile.TarInfo(name=target.name)
            info.size = len(data)
            stream = io.BytesIO()
            with tarfile.open(fileobj=stream, mode="w") as tar:
                tar.addfile(info, io.BytesIO(data))
            container = self._container
            container.exec_run(cmd=["mkdir", "-p", str(target.parent)])
            container.put_archive(str(target.parent), stream.getvalue())

        await asyncio.to_thread(_write)

    async def read_file(self, relpath: str) -> str:
        def _read() -> str:
            target = _container_path(relpath)
            container = self._container
            result = container.exec_run(cmd=["cat", str(target)])
            if result.exit_code != 0:
                raise OSError(f"cannot read {relpath!r} in container")
            return bytes(result.output).decode("utf-8", errors="replace")

        return await asyncio.to_thread(_read)

    async def close(self) -> None:
        def _stop() -> None:
            self._container.stop(timeout=5)
            self._container.remove(force=True)

        await asyncio.to_thread(_stop)


class DockerSandbox(Sandbox):
    def __init__(self, image: str = "python:3.12-slim", *, allow_egress: bool = False) -> None:
        self.name = "docker"
        self._image = image
        self._allow_egress = allow_egress
        self._client = docker.from_env()

    async def open(self, *, workdir: str, snapshot_id: str | None = None) -> SandboxSession:
        image = snapshot_id or self._image
        # Bind-mount ONLY the mission workspace: the container sees the anchor/git history it must
        # work on and nothing else of the host. Without this the container's /workspace is empty
        # and the agent would be isolated from its own repo.
        host_workdir = os.path.abspath(workdir)
        os.makedirs(host_workdir, exist_ok=True)

        def _start() -> Container:
            # Network is OFF unless the caller opted into egress: the dispatcher gates egress tools,
            # but ``run_command`` takes an arbitrary argv (curl, pip install, a raw socket), so the
            # gate has to also exist at the container boundary. CIS Docker benchmark default-sec.
            container = self._client.containers.run(
                image,
                command="sleep infinity",
                detach=True,
                working_dir=_WORKDIR,
                volumes={host_workdir: {"bind": _WORKDIR, "mode": "rw"}},
                network_disabled=not self._allow_egress,
                cap_drop=["ALL"],
                security_opt=["no-new-privileges"],
                mem_limit="2g",
                pids_limit=512,
                tty=False,
            )
            container.exec_run(cmd=["mkdir", "-p", _WORKDIR])
            return container

        container = await asyncio.to_thread(_start)
        return DockerSandboxSession(container)

    async def snapshot(self, session: SandboxSession) -> Snapshot:
        assert isinstance(session, DockerSandboxSession)

        def _commit() -> str:
            image = session._container.commit()
            return str(image.id)

        snapshot_id = await asyncio.to_thread(_commit)
        return Snapshot(snapshot_id=snapshot_id, kind="docker")
