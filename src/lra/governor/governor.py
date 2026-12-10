"""Pre-emptive budget governor + loop detector."""

from __future__ import annotations

from collections import Counter

from pydantic import BaseModel

from lra.governor.cost import CostLedger


class GovernorDecision(BaseModel):
    """Whether the next step may proceed, and why."""

    allow: bool
    reason: str
    projected_usd: float
    spent_usd: float
    ceiling_usd: float


class BudgetGovernor:
    """Refuses the next step *before* it runs if it would breach the spend/iteration ceiling."""

    def __init__(self, *, ceiling_usd: float, max_cycles: int) -> None:
        self._ceiling = ceiling_usd
        self._max_cycles = max_cycles

    def authorize_next(
        self, ledger: CostLedger, *, cycles_done: int, projected_usd: float | None = None
    ) -> GovernorDecision:
        spent = ledger.total_usd
        # Estimate the next step's cost from history if not supplied.
        estimate = projected_usd if projected_usd is not None else ledger.mean_usd_per_cycle()
        projected_total = spent + estimate

        if cycles_done >= self._max_cycles:
            return self._deny("max cycles reached", projected_total, spent)
        if projected_total > self._ceiling:
            return self._deny("projected spend exceeds ceiling", projected_total, spent)
        return GovernorDecision(
            allow=True,
            reason="within budget",
            projected_usd=projected_total,
            spent_usd=spent,
            ceiling_usd=self._ceiling,
        )

    def _deny(self, reason: str, projected: float, spent: float) -> GovernorDecision:
        return GovernorDecision(
            allow=False,
            reason=reason,
            projected_usd=projected,
            spent_usd=spent,
            ceiling_usd=self._ceiling,
        )


class LoopDetector:
    """Flags oscillation: the same (state, action) signature recurring too often.

    The signature the runners use is ``item:blocked:<head_sha>``, so a slow item that keeps making
    real progress (a new commit each cycle) is never mistaken for a loop, while a cycle that fails
    verification without changing the tree trips after ``threshold`` attempts.
    """

    def __init__(self, *, threshold: int = 3) -> None:
        self._threshold = threshold
        self._counts: Counter[str] = Counter()

    def observe(self, signature: str) -> bool:
        """Record a (state, action) signature; return True if it has now looped past threshold."""
        self._counts[signature] += 1
        return self._counts[signature] >= self._threshold

    def reset(self, signature: str | None = None) -> None:
        if signature is None:
            self._counts.clear()
        else:
            self._counts.pop(signature, None)
