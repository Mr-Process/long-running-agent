"""Integration test for the multi-agent orchestrator (full org flow, offline stub)."""

from __future__ import annotations

from pathlib import Path

import pytest

from lra.agents.orchestrator import Orchestrator
from lra.config import Settings
from lra.contracts.state import Checklist, ChecklistItem
from lra.state import git_ops


@pytest.mark.asyncio
async def test_orchestrator_completes_mission_with_org(tmp_path: Path) -> None:
    settings = Settings(
        model_backend="stub", budget_usd_ceiling=100.0, max_cycles=20, allow_insecure_local=True
    )
    orchestrator = Orchestrator(settings, research_per_item=1, do_review=True)
    checklist = Checklist(
        items=[
            ChecklistItem(id="01", description="do thing one"),
            ChecklistItem(id="02", description="do thing two"),
        ]
    )

    summary = await orchestrator.run_mission(
        workdir=str(tmp_path), title="Org test", description="exercise the org", checklist=checklist
    )

    assert summary.items_total == 2
    assert summary.items_done == 2
    assert summary.completed
    assert summary.stopped_reason == "complete"
    # Real git history with one verified-completion commit per item.
    completed = sum(1 for line in git_ops.log_oneline(tmp_path, 100) if "lra: complete" in line)
    assert completed == 2
