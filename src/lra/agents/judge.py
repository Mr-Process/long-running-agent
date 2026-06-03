"""Agent-as-a-Judge — calibrated LLM scoring for fuzzy criteria and evolution gating.

Used (a) as an ADVISORY online judge over sampled traces, and (b) as the promotion gate for
offline-evolved prompts/skills (alongside the deterministic verifier + replay). Deliberately
independent of and unwritable-by the agents it judges. Returns a structured verdict; defaults to
fail on unparseable output (never silently 'passes').
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from lra.contracts.model import ModelMessage, ModelProvider


@dataclass
class Verdict:
    passed: bool
    score: float
    rationale: str


def _extract_obj(text: str) -> dict[str, object] | None:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


class AgentAsJudge:
    """Scores a candidate against a rubric using an independent model."""

    def __init__(self, model: ModelProvider) -> None:
        self._model = model

    async def judge(self, *, candidate: str, rubric: str) -> Verdict:
        result = await self._model.complete(
            [
                ModelMessage(
                    role="system",
                    content=(
                        "You are an impartial judge. Reply ONLY with JSON: "
                        '{"pass": <bool>, "score": <0..1>, "rationale": "<short>"}.'
                    ),
                ),
                ModelMessage(
                    role="user", content=f"Rubric:\n{rubric}\n\nCandidate:\n{candidate[:8000]}"
                ),
            ]
        )
        obj = _extract_obj(result.text)
        if obj is None:
            return Verdict(passed=False, score=0.0, rationale="unparseable judge output")
        raw_score = obj.get("score", 0.0)
        score = float(raw_score) if isinstance(raw_score, int | float) else 0.0
        return Verdict(
            passed=bool(obj.get("pass", False)),
            score=score,
            rationale=str(obj.get("rationale", "")),
        )
