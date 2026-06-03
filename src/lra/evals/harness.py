"""Offline eval harness.

Runs a versioned gold set of cases through a scorer (the Agent-as-Judge for fuzzy criteria;
deterministic checks where possible) and reports a pass rate. Gated in CI to block self-inflicted
regressions, and used as the promotion gate for offline-evolved prompts/skills. The same cases can
be replayed against a candidate prompt to confirm no regression before promotion.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lra.contracts.model import ModelProvider


@dataclass
class EvalCase:
    name: str
    candidate: str
    rubric: str


@dataclass
class EvalCaseResult:
    name: str
    passed: bool
    score: float
    rationale: str


@dataclass
class EvalReport:
    results: list[EvalCaseResult] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        return sum(1 for r in self.results if r.passed) / len(self.results) if self.results else 0.0

    @property
    def mean_score(self) -> float:
        return sum(r.score for r in self.results) / len(self.results) if self.results else 0.0


async def run_eval_suite(*, model: ModelProvider, cases: list[EvalCase]) -> EvalReport:
    """Judge each case and aggregate into a report (pass rate + mean score)."""
    # Imported lazily to avoid an import cycle (agents -> evals.harness -> agents.judge).
    from lra.agents.judge import AgentAsJudge

    judge = AgentAsJudge(model)
    results: list[EvalCaseResult] = []
    for case in cases:
        verdict = await judge.judge(candidate=case.candidate, rubric=case.rubric)
        results.append(
            EvalCaseResult(
                name=case.name,
                passed=verdict.passed,
                score=verdict.score,
                rationale=verdict.rationale,
            )
        )
    return EvalReport(results=results)
