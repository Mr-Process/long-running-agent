"""Tests for failover, context compaction, the evolution gate, and doc-schema migrators."""

from __future__ import annotations

import pytest

from lra.agent.compaction import compact_messages
from lra.agents.evolution import evolve_and_gate
from lra.contracts.model import ModelMessage, ModelProvider, TurnResult, Usage
from lra.evals.harness import EvalCase
from lra.model.failover import FailoverModel
from lra.model.stub import StubModel
from lra.state.migrations import migrate, register


class _AlwaysFails(ModelProvider):
    name = "fails"

    async def complete(
        self,
        messages: list[ModelMessage],
        *,
        tools: list[dict[str, object]] | None = None,
        max_tokens: int | None = None,
    ) -> TurnResult:
        raise RuntimeError("boom")

    def estimate_cost_usd(self, usage: Usage) -> float:
        return 0.0


@pytest.mark.asyncio
async def test_failover_uses_backup() -> None:
    fm = FailoverModel([_AlwaysFails(), StubModel(script=[TurnResult(text="backup ok")])])
    result = await fm.complete([ModelMessage(role="user", content="hi")])
    assert result.text == "backup ok"


@pytest.mark.asyncio
async def test_failover_raises_when_all_fail() -> None:
    fm = FailoverModel([_AlwaysFails()])
    with pytest.raises(RuntimeError):
        await fm.complete([ModelMessage(role="user", content="hi")])


@pytest.mark.asyncio
async def test_compaction_summarizes_old_turns() -> None:
    messages = [ModelMessage(role="system", content="sys")] + [
        ModelMessage(role="user", content=f"turn {i}") for i in range(10)
    ]
    model = StubModel(script=[TurnResult(text="SUMMARY")])
    out = await compact_messages(model=model, messages=messages, keep_last=2)
    assert out[0].role == "system"
    assert "compacted summary" in out[1].content
    assert "SUMMARY" in out[1].content
    assert out[-1].content == "turn 9"
    assert len(out) == 1 + 1 + 2


@pytest.mark.asyncio
async def test_compaction_noop_when_short() -> None:
    messages = [ModelMessage(role="system", content="sys"), ModelMessage(role="user", content="a")]
    out = await compact_messages(model=StubModel(), messages=messages, keep_last=4)
    assert out == messages


@pytest.mark.asyncio
async def test_evolution_gate_promotes_when_not_worse() -> None:
    model = StubModel(
        script=[
            TurnResult(text="improved prompt"),
            TurnResult(text='{"pass": true, "score": 1.0, "rationale": "ok"}'),
            TurnResult(text='{"pass": true, "score": 1.0, "rationale": "ok"}'),
        ]
    )
    cases = [EvalCase(name="a", candidate="x", rubric="r")]
    result = await evolve_and_gate(
        model=model,
        role="lead",
        current_prompt="old",
        failure_traces=[],
        baseline_cases=cases,
        candidate_cases=cases,
    )
    assert result.promoted
    assert result.candidate.prompt == "improved prompt"


def test_doc_schema_migrators() -> None:
    @register("test_artifact", 1)
    def _v1_to_v2(data: dict[str, object]) -> dict[str, object]:
        updated = dict(data)
        updated["schema_version"] = 2
        updated["new_field"] = True
        return updated

    out = migrate("test_artifact", {"schema_version": 1}, target_version=2)
    assert out["schema_version"] == 2
    assert out["new_field"] is True
