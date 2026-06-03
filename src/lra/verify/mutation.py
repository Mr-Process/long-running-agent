"""Mutation-testing wrapper (verifier-trust signal).

Coverage says lines RAN; mutation score says the tests would CATCH a bug in them. A high mutation
score is the strongest evidence the deterministic gate is trustworthy. Thin wrapper around a
mutation tool (e.g. ``mutmut``); parses the surviving/killed counts. Requires the tool installed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from lra.execution.proc import run_proc

_KILLED_RE = re.compile(r"(\d+)\s+killed", re.IGNORECASE)
_SURVIVED_RE = re.compile(r"(\d+)\s+survived", re.IGNORECASE)


@dataclass
class MutationResult:
    killed: int
    survived: int
    raw_tail: str

    @property
    def score(self) -> float:
        total = self.killed + self.survived
        return self.killed / total if total else 0.0


async def run_mutation_testing(
    workdir: str, *, command: list[str] | None = None, timeout_s: int = 1800
) -> MutationResult:
    """Run mutation testing in ``workdir`` and parse killed/survived counts."""
    cmd = command or ["uv", "run", "mutmut", "run"]
    result = await run_proc(cmd, cwd=workdir, timeout_s=timeout_s)
    combined = f"{result.stdout}\n{result.stderr}"
    killed_match = _KILLED_RE.search(combined)
    survived_match = _SURVIVED_RE.search(combined)
    return MutationResult(
        killed=int(killed_match.group(1)) if killed_match else 0,
        survived=int(survived_match.group(1)) if survived_match else 0,
        raw_tail=combined[-2000:],
    )
