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

from lra.contracts.sandbox import ExecResult, Sandbox, SandboxSession, Snapshot

_WORKDIR = "/workspace"


def _container_path(relpath: str) -> PurePosixPath:
    """Resolve a model-supplied path inside the container workspace, refusing escapes."""
    candidate = PurePosixPath(relpath)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"path {relpath!r} is outside the workspace root")
    return PurePosixPath(_WORKDIR) / candidate


class DockerSandboxSession(SandboxSession):
    def __init__(self, container: object, workdir: str = _WORKDIR) -> None:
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
            result = self._container.exec_run(  # type: ignore[attr-defined]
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

        return await asyncio.wait_for(asyncio.to_thread(_run), timeout=timeout_s)

    async def write_file(self, relpath: str, content: str) -> None:
        def _write() -> None:
            data = content.encode("utf-8")
            target = _container_path(relpath)
            info = tarfile.TarInfo(name=target.name)
            info.size = len(data)
            stream = io.BytesIO()
            with tarfile.open(fileobj=stream, mode="w") as tar:
                tar.addfile(info, io.BytesIO(data))
            container = self._container  # type: ignore[attr-defined]
            container.exec_run(cmd=["mkdir", "-p", str(target.parent)])
            container.put_archive(str(target.parent), stream.getvalue())

        await asyncio.to_thread(_write)

    async def read_file(self, relpath: str) -> str:
        def _read() -> str:
            target = _container_path(relpath)
            container = self._container  # type: ignore[attr-defined]
            result = container.exec_run(cmd=["cat", str(target)])
            if result.exit_code != 0:
                raise OSError(f"cannot read {relpath!r} in container")
            return bytes(result.output).decode("utf-8", errors="replace")

        return await asyncio.to_thread(_read)

    async def close(self) -> None:
        def _stop() -> None:
            self._container.stop(timeout=5)  # type: ignore[attr-defined]
            self._container.remove(force=True)  # type: ignore[attr-defined]

        await asyncio.to_thread(_stop)


class DockerSandbox(Sandbox):
    def __init__(self, image: str = "python:3.12-slim") -> None:
        self.name = "docker"
        self._image = image
        self._client = docker.from_env()

    async def open(self, *, workdir: str, snapshot_id: str | None = None) -> SandboxSession:
        image = snapshot_id or self._image
        # Bind-mount ONLY the mission workspace: the container sees the anchor/git history it must
        # work on and nothing else of the host. Without this the container's /workspace is empty
        # and the agent would be isolated from its own repo.
        host_workdir = os.path.abspath(workdir)
        os.makedirs(host_workdir, exist_ok=True)

        def _start() -> object:
            container = self._client.containers.run(
                image,
                command="sleep infinity",
                detach=True,
                working_dir=_WORKDIR,
                volumes={host_workdir: {"bind": _WORKDIR, "mode": "rw"}},
                tty=False,
            )
            container.exec_run(cmd=["mkdir", "-p", _WORKDIR])
            return container

        container = await asyncio.to_thread(_start)
        return DockerSandboxSession(container)

    async def snapshot(self, session: SandboxSession) -> Snapshot:
        assert isinstance(session, DockerSandboxSession)

        def _commit() -> str:
            image = session._container.commit()  # type: ignore[attr-defined]
            return str(image.id)

        snapshot_id = await asyncio.to_thread(_commit)
        return Snapshot(snapshot_id=snapshot_id, kind="docker")
