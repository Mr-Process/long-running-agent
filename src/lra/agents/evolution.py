"""Offline evolution gate: propose → evaluate → promote only if it improves.

The offline self-improvement orchestration (runs between missions, never on a live run). It asks
the Evolver for an improved prompt, evaluates baseline vs candidate on a held-out eval set, and
promotes ONLY if the candidate is at least as good (plus an improvement margin). A real deployment
also replays recorded missions; this is the gate skeleton those plug into.
"""

from __future__ import annotations

from dataclasses import dataclass

from lra.agents.evolver import PromptCandidate, PromptEvolver
from lra.contracts.model import ModelProvider
from lra.evals.harness import EvalCase, run_eval_suite


@dataclass
class EvolutionResult:
    promoted: bool
    candidate: PromptCandidate
    baseline_pass_rate: float
    candidate_pass_rate: float
    reason: str


async def evolve_and_gate(
    *,
    model: ModelProvider,
    role: str,
    current_prompt: str,
    failure_traces: list[str],
    baseline_cases: list[EvalCase],
    candidate_cases: list[EvalCase],
    min_improvement: float = 0.0,
) -> EvolutionResult:
    """Propose an improved prompt and promote it only if it beats baseline by ``min_improvement``."""
    candidate = await PromptEvolver(model).propose(
        role=role, current_prompt=current_prompt, failure_traces=failure_traces
    )
    baseline = await run_eval_suite(model=model, cases=baseline_cases)
    evolved = await run_eval_suite(model=model, cases=candidate_cases)
    promoted = evolved.pass_rate >= baseline.pass_rate + min_improvement
    reason = (
        "candidate improved (or matched) baseline"
        if promoted
        else "candidate did not beat baseline; rejected"
    )
    return EvolutionResult(
        promoted=promoted,
        candidate=candidate,
        baseline_pass_rate=baseline.pass_rate,
        candidate_pass_rate=evolved.pass_rate,
        reason=reason,
    )
