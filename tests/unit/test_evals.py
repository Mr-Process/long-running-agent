"""Test the offline eval harness aggregation."""

from __future__ import annotations

import pytest

from lra.contracts.model import TurnResult
from lra.evals.harness import EvalCase, run_eval_suite
from lra.model.stub import StubModel


@pytest.mark.asyncio
async def test_eval_suite_aggregates_pass_rate() -> None:
    model = StubModel(
        script=[
            TurnResult(text='{"pass": true, "score": 1.0, "rationale": "ok"}'),
            TurnResult(text='{"pass": false, "score": 0.2, "rationale": "bad"}'),
        ]
    )
    report = await run_eval_suite(
        model=model,
        cases=[
            EvalCase(name="a", candidate="x", rubric="r"),
            EvalCase(name="b", candidate="y", rubric="r"),
        ],
    )
    assert len(report.results) == 2
    assert report.pass_rate == 0.5
    assert report.results[0].passed
    assert not report.results[1].passed
