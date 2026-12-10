"""The verification contract — the only authority that can mark work "done".

This is the heart of long-horizon reliability: per-step errors compound, so progress is gated
by DETERMINISTIC checks (exit codes from tests/lint/build/typecheck), not by an LLM's say-so.
A checklist item flips to done ONLY when ``VerificationResult.all_green`` is True.

Swapping the ``Verifier`` is how the engine adapts to other domains — but reliability is only
ever as good as the verifier the domain can provide (see docs/architecture.md, honesty policy).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from lra.contracts.sandbox import SandboxSession


class Check(BaseModel):
    """A single deterministic check: an argv run in the work directory."""

    name: str
    command: list[str]
    # If True, a non-zero exit blocks progress. Advisory checks (e.g. an LLM-judge) set False.
    gating: bool = True


class CheckResult(BaseModel):
    """The real outcome of running a ``Check``."""

    name: str
    passed: bool
    exit_code: int
    duration_s: float = 0.0
    # Pointer to the full log in the object store (claim-check), to keep results compact.
    output_ref: str | None = None


class VerificationResult(BaseModel):
    """Aggregate verdict over a set of checks."""

    all_green: bool
    results: list[CheckResult] = Field(default_factory=list)

    @classmethod
    def from_results(cls, results: list[CheckResult]) -> VerificationResult:
        """Build a verdict; ``all_green`` requires every *gating* check to pass."""
        all_green = all(r.passed for r in results)
        return cls(all_green=all_green, results=results)


@runtime_checkable
class Verifier(Protocol):
    """Runs deterministic checks and returns ground-truth pass/fail. Impl: ``src/lra/verify/``."""

    async def verify(
        self,
        workdir: str,
        checks: list[Check],
        session: SandboxSession | None = None,
    ) -> VerificationResult:
        """Run ``checks`` in ``workdir`` (inside ``session`` when it is a real sandbox)."""
        ...
