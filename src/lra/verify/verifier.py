"""``DeterministicVerifier`` — the only authority that can mark work "done".

Runs each ``Check`` as a real subprocess in the work directory and aggregates exit codes into a
``VerificationResult``. This is exit-code ground truth, not an LLM's opinion — the single most
important lever on long-horizon reliability (per-step errors compound, so every step is gated by
a deterministic check). Advisory (non-gating) checks are recorded but never block.

When the mission runs in a container/VM the checks run *inside that sandbox* (via
``session.exec``): the artifact under test is the sandboxed workspace, and running the tests on the
host instead would both test a different tree and hand a model-written test suite the host.
"""

from __future__ import annotations

from lra.contracts.sandbox import ExecResult, SandboxSession
from lra.contracts.verify import Check, CheckResult, VerificationResult
from lra.execution.proc import run_proc


class DeterministicVerifier:
    """Implements the ``Verifier`` protocol by shelling out to real check commands."""

    def __init__(self, *, default_timeout_s: int = 1200) -> None:
        self._timeout = default_timeout_s

    async def verify(
        self,
        workdir: str,
        checks: list[Check],
        session: SandboxSession | None = None,
    ) -> VerificationResult:
        results: list[CheckResult] = []
        for check in checks:
            outcome = await self._run(check.command, workdir, session)
            results.append(
                CheckResult(
                    name=check.name,
                    passed=outcome.ok,
                    exit_code=outcome.exit_code,
                )
            )
        # The gate requires every GATING check to pass; advisory checks are recorded only.
        all_green = all(
            result.passed for check, result in zip(checks, results, strict=True) if check.gating
        )
        return VerificationResult(all_green=all_green, results=results)

    async def _run(
        self, command: list[str], workdir: str, session: SandboxSession | None
    ) -> ExecResult:
        # shortcut: only container/VM sessions advertise ``is_sandboxed``; a local session is the
        # host by definition, so a host subprocess is the same thing there. Upgrade if a backend
        # needs remote-but-untrusted execution.
        if session is not None and getattr(session, "is_sandboxed", False):
            return await session.exec(command, timeout_s=self._timeout)
        return await run_proc(command, cwd=workdir, timeout_s=self._timeout)


def default_python_checks() -> list[Check]:
    """The standard deterministic gate for a uv-managed Python repo."""
    return [
        Check(name="ruff", command=["uv", "run", "ruff", "check", "."]),
        Check(name="mypy", command=["uv", "run", "mypy"]),
        Check(name="pytest", command=["uv", "run", "pytest", "-q"]),
    ]
