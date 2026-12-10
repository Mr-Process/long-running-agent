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
    """Append-only ledger of spend for one mission.

    ``entries`` keeps only the most recent ``max_entries`` turns so a multi-week mission cannot grow
    the process without bound. The running totals are maintained incrementally, so spend reported
    to the governor stays exact even after old entries are evicted.
    """

    entries: list[CostEntry] = Field(default_factory=list)
    max_entries: int = 5000
    total_usd: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    turns_seen: int = 0
    cycles_seen: int = 0
    last_cycle_id: str = ""

    def record(self, *, cycle_id: str, usage: Usage, usd: float) -> CostEntry:
        entry = CostEntry(
            cycle_id=cycle_id,
            model=usage.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            usd=usd,
        )
        self.entries.append(entry)
        self.total_usd += usd
        self.total_input_tokens += usage.input_tokens
        self.total_output_tokens += usage.output_tokens
        self.turns_seen += 1
        # A cycle is many turns; counting records as cycles under-projected the next cycle's cost
        # (the governor's estimate) by the number of turns per cycle, so track distinct ids.
        if cycle_id != self.last_cycle_id:
            self.cycles_seen += 1
            self.last_cycle_id = cycle_id
        if len(self.entries) > self.max_entries > 0:
            del self.entries[: len(self.entries) - self.max_entries]
        return entry

    def mean_usd_per_turn(self) -> float:
        """Average spend per model turn."""
        return self.total_usd / self.turns_seen if self.turns_seen else 0.0

    def mean_usd_per_cycle(self) -> float:
        """Average spend per cycle (the unit the budget governor authorizes)."""
        return self.total_usd / self.cycles_seen if self.cycles_seen else 0.0
