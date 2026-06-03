"""The cost ledger — real spend, accumulated from real token usage.

Every model turn appends an entry computed from the provider's reported ``Usage`` via the
provider's own ``estimate_cost_usd`` (so local/free backends record genuine ``$0`` while still
tracking tokens). The running totals feed the budget governor and the observability view.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from lra.contracts.model import Usage


class CostEntry(BaseModel):
    """One recorded model turn."""

    cycle_id: str
    model: str
    input_tokens: int
    output_tokens: int
    usd: float


class CostLedger(BaseModel):
    """Append-only ledger of spend for one mission."""

    entries: list[CostEntry] = Field(default_factory=list)

    def record(self, *, cycle_id: str, usage: Usage, usd: float) -> CostEntry:
        entry = CostEntry(
            cycle_id=cycle_id,
            model=usage.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            usd=usd,
        )
        self.entries.append(entry)
        return entry

    @property
    def total_usd(self) -> float:
        return sum(e.usd for e in self.entries)

    @property
    def total_input_tokens(self) -> int:
        return sum(e.input_tokens for e in self.entries)

    @property
    def total_output_tokens(self) -> int:
        return sum(e.output_tokens for e in self.entries)

    def mean_usd_per_cycle(self) -> float:
        cycles = {e.cycle_id for e in self.entries}
        return self.total_usd / len(cycles) if cycles else 0.0
