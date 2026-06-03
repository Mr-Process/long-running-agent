"""Verifier-trust bootstrap.

"Green" only means "correct" if the tests actually exercise the code. Before trusting the
deterministic gate on a brownfield repo (and before enabling parallel writers), measure coverage
(and, when available, mutation score). Until trust clears a threshold, the system should move
deliberately and force coverage of touched lines.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from lra.execution.proc import run_proc

_TOTAL_RE = re.compile(r"TOTAL\s+\d+\s+\d+\s+(\d+)%")


def parse_coverage_pct(text: str) -> float:
    """Parse the total coverage fraction (0..1) from `pytest --cov` / `coverage` output."""
    match = _TOTAL_RE.search(text)
    return float(match.group(1)) / 100.0 if match else 0.0


@dataclass
class VerifierTrust:
    coverage_pct: float
    trusted: bool
    raw_tail: str


class TrustBootstrap:
    """Measures whether the deterministic gate is trustworthy enough to gate on."""

    def __init__(self, *, coverage_threshold: float = 0.6, timeout_s: int = 900) -> None:
        self._threshold = coverage_threshold
        self._timeout = timeout_s

    async def measure(self, workdir: str, *, command: list[str] | None = None) -> VerifierTrust:
        cmd = command or ["uv", "run", "pytest", "--cov", "--cov-report=term-missing", "-q"]
        result = await run_proc(cmd, cwd=workdir, timeout_s=self._timeout)
        combined = f"{result.stdout}\n{result.stderr}"
        pct = parse_coverage_pct(combined)
        return VerifierTrust(
            coverage_pct=pct, trusted=pct >= self._threshold, raw_tail=combined[-2000:]
        )
