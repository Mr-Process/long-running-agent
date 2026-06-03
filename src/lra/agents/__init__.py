"""The agent org: role definitions + the role 'brains' (Planner, Reviewer, Researcher, ...)."""

from lra.agents.evolution import EvolutionResult, evolve_and_gate
from lra.agents.evolver import PromptCandidate, PromptEvolver
from lra.agents.judge import AgentAsJudge, Verdict
from lra.agents.planner import Planner, parse_checklist
from lra.agents.reflection import reflect_on_failure
from lra.agents.reviewer import Reviewer, ReviewResult, Tester
from lra.agents.roles import ROLES, ModelTier, RoleSpec, claude_model_for
from lra.agents.router import model_for_role
from lra.agents.specialists import Auditor, Implementer, Integrator, Librarian
from lra.agents.subagent import SubAgent, SubAgentResult
from lra.agents.team import research_fanout

__all__ = [
    "ROLES",
    "AgentAsJudge",
    "Auditor",
    "EvolutionResult",
    "Implementer",
    "Integrator",
    "Librarian",
    "ModelTier",
    "Planner",
    "PromptCandidate",
    "PromptEvolver",
    "ReviewResult",
    "Reviewer",
    "RoleSpec",
    "SubAgent",
    "SubAgentResult",
    "Tester",
    "Verdict",
    "claude_model_for",
    "evolve_and_gate",
    "model_for_role",
    "parse_checklist",
    "reflect_on_failure",
    "research_fanout",
]
