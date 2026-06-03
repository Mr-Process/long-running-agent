"""Docker sandbox — real isolation behind the same ``Sandbox`` interface.

Runs commands inside a container (default ``python:3.12-slim``) with a dedicated ``/workspace``.
Snapshots commit the container to an image, whose id is stored in the durable workflow for
recovery/branching. Requires the ``sandbox`` extra (``docker``). Untested in CI (needs a Docker
daemon); the contract matches ``LocalSandbox`` so the agent loop is unchanged.
"""

from __future__ import annotations

import asyncio
import io
import tarfile
from pathlib import PurePosixPath

import docker

from lra.contracts.sandbox import ExecResult, Sandbox, SandboxSession, Snapshot

_WORKDIR = "/workspace"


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

        return await asyncio.to_thread(_run)

    async def write_file(self, relpath: str, content: str) -> None:
        def _write() -> None:
            data = content.encode("utf-8")
            target = PurePosixPath(self.workdir) / relpath
            info = tarfile.TarInfo(name=target.name)
            info.size = len(data)
            stream = io.BytesIO()
            with tarfile.open(fileobj=stream, mode="w") as tar:
                tar.addfile(info, io.BytesIO(data))
            self._container.exec_run(cmd=["mkdir", "-p", str(target.parent)])  # type: ignore[attr-defined]
            self._container.put_archive(str(target.parent), stream.getvalue())  # type: ignore[attr-defined]

        await asyncio.to_thread(_write)

    async def read_file(self, relpath: str) -> str:
        def _read() -> str:
            target = PurePosixPath(self.workdir) / relpath
            result = self._container.exec_run(cmd=["cat", str(target)])  # type: ignore[attr-defined]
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

        def _start() -> object:
            container = self._client.containers.run(
                image,
                command="sleep infinity",
                detach=True,
                working_dir=_WORKDIR,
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
