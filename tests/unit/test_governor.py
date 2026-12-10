"""Tests for the pre-emptive budget governor, cost ledger, and loop detector."""

from __future__ import annotations

import pytest

from lra.contracts.model import Usage
from lra.governor.cost import CostLedger
from lra.governor.governor import BudgetGovernor, LoopDetector


def test_cost_ledger_totals() -> None:
    ledger = CostLedger()
    ledger.record(
        cycle_id="c1", usage=Usage(input_tokens=100, output_tokens=50, model="m"), usd=0.5
    )
    ledger.record(
        cycle_id="c2", usage=Usage(input_tokens=200, output_tokens=20, model="m"), usd=1.5
    )
    assert ledger.total_usd == 2.0
    assert ledger.total_input_tokens == 300
    assert ledger.total_output_tokens == 70
    assert ledger.mean_usd_per_cycle() == 1.0


def test_cost_ledger_bounds_memory_but_keeps_exact_totals() -> None:
    """A thousand-cycle mission must not retain a thousand entries; totals stay exact."""
    ledger = CostLedger(max_entries=10)
    for i in range(250):
        ledger.record(
            cycle_id=f"c{i}", usage=Usage(input_tokens=1, output_tokens=1, model="m"), usd=0.01
        )
    assert len(ledger.entries) == 10  # bounded
    assert ledger.entries[-1].cycle_id == "c249"  # newest kept
    assert ledger.total_usd == pytest.approx(2.5)  # exact despite eviction
    assert ledger.total_input_tokens == 250
    assert ledger.mean_usd_per_cycle() == pytest.approx(0.01)


def test_governor_allows_within_budget() -> None:
    ledger = CostLedger()
    ledger.record(cycle_id="c1", usage=Usage(model="m"), usd=1.0)
    gov = BudgetGovernor(ceiling_usd=10.0, max_cycles=100)
    decision = gov.authorize_next(ledger, cycles_done=1, projected_usd=2.0)
    assert decision.allow
    assert decision.projected_usd == 3.0


def test_governor_denies_when_projected_exceeds_ceiling() -> None:
    ledger = CostLedger()
    ledger.record(cycle_id="c1", usage=Usage(model="m"), usd=9.5)
    gov = BudgetGovernor(ceiling_usd=10.0, max_cycles=100)
    decision = gov.authorize_next(ledger, cycles_done=1, projected_usd=1.0)
    assert not decision.allow
    assert "ceiling" in decision.reason


def test_governor_denies_at_max_cycles() -> None:
    gov = BudgetGovernor(ceiling_usd=1_000_000.0, max_cycles=3)
    decision = gov.authorize_next(CostLedger(), cycles_done=3, projected_usd=0.0)
    assert not decision.allow
    assert "max cycles" in decision.reason


def test_loop_detector_trips_after_threshold() -> None:
    detector = LoopDetector(threshold=3)
    assert not detector.observe("01:edit")
    assert not detector.observe("01:edit")
    assert detector.observe("01:edit")  # third occurrence → looping
    detector.reset("01:edit")
    assert not detector.observe("01:edit")


def test_loop_detector_ignores_cycles_that_changed_the_tree() -> None:
    """Distinct commit shas must count as distinct signatures (real progress)."""
    detector = LoopDetector(threshold=3)
    for sha in ("aaa", "bbb", "ccc", "ddd"):
        assert not detector.observe(f"01:blocked:{sha}")
    # No progress at all: the same sha recurs and trips.
    assert not detector.observe("01:blocked:same")
    assert not detector.observe("01:blocked:same")
    assert detector.observe("01:blocked:same")
