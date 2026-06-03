"""The governor: pre-emptive cost control + loop/oscillation detection.

A buggy or hijacked agent over a multi-week run can burn an unbounded bill or spin forever. The
governor refuses the NEXT step *before* it runs if projected spend/iterations would breach the
ceiling (alerting-after-the-fact is too late), and detects repeated (state, action) signatures so
an oscillating agent is stopped and re-planned rather than thrashing.
"""

from lra.governor.cost import CostLedger
from lra.governor.governor import BudgetGovernor, GovernorDecision, LoopDetector

__all__ = ["BudgetGovernor", "CostLedger", "GovernorDecision", "LoopDetector"]
