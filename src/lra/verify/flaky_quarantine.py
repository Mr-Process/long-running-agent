"""Flaky-test quarantine.

A flaky check shouldn't gate progress (or it makes 'green' unreliable). Quarantined checks still
run — for visibility / flake-rate tracking — but as NON-gating, so they don't block a verified item.
"""

from __future__ import annotations

from lra.contracts.verify import Check


class FlakyQuarantine:
    def __init__(self) -> None:
        self._flaky: set[str] = set()

    def mark_flaky(self, name: str) -> None:
        self._flaky.add(name)

    def is_flaky(self, name: str) -> bool:
        return name in self._flaky

    def partition(self, checks: list[Check]) -> tuple[list[Check], list[Check]]:
        """Split into (gating, quarantined); quarantined checks are forced non-gating."""
        gating: list[Check] = []
        quarantined: list[Check] = []
        for check in checks:
            if check.name in self._flaky:
                quarantined.append(check.model_copy(update={"gating": False}))
            else:
                gating.append(check)
        return gating, quarantined
