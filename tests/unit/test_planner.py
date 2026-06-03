"""Tests for the Planner (mission intake → checklist) and its robust parsing."""

from __future__ import annotations

import pytest

from lra.agents.planner import Planner, parse_checklist
from lra.contracts.model import TurnResult
from lra.model.stub import StubModel


def test_parse_checklist_from_json_array() -> None:
    text = '[{"description": "add model", "depends_on": []}, {"description": "add tests", "depends_on": ["01"]}]'
    items = parse_checklist(text)
    assert [i.id for i in items] == ["01", "02"]
    assert items[1].depends_on == ["01"]


def test_parse_checklist_tolerates_prose_wrapping() -> None:
    text = 'Sure! Here is the plan:\n[{"description": "do x"}]\nHope that helps.'
    items = parse_checklist(text)
    assert len(items) == 1
    assert items[0].description == "do x"


def test_parse_checklist_empty_on_garbage() -> None:
    assert parse_checklist("no json here") == []


@pytest.mark.asyncio
async def test_planner_uses_model_output() -> None:
    model = StubModel(
        script=[TurnResult(text='[{"description": "step one"}, {"description": "step two"}]')]
    )
    checklist = await Planner(model).plan(title="T", description="D")
    assert [i.description for i in checklist.items] == ["step one", "step two"]


@pytest.mark.asyncio
async def test_planner_falls_back_to_single_item() -> None:
    model = StubModel(script=[TurnResult(text="I cannot plan this.")])
    checklist = await Planner(model).plan(title="T", description="build the thing")
    assert len(checklist.items) == 1
    assert checklist.items[0].description == "build the thing"
