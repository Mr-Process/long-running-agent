"""Per-role model routing.

High-leverage roles (Planner/Lead/Reviewer/Judge) get Opus; mid roles Sonnet; cheap search Haiku.
Only meaningful for the Claude backend; other backends use the single configured model. This keeps
cost proportional to the value of each role's judgment.
"""

from __future__ import annotations

from lra.agents.roles import ROLES, claude_model_for
from lra.config import Settings, get_settings
from lra.contracts.model import ModelProvider
from lra.model import build_provider


def model_for_role(role_name: str, settings: Settings | None = None) -> ModelProvider:
    """Return a model tuned to ``role_name``'s tier (Claude backend) or the default model."""
    settings = settings or get_settings()
    role = ROLES.get(role_name)
    if settings.model_backend == "claude" and settings.anthropic_api_key and role is not None:
        from lra.model.claude import ClaudeModel

        return ClaudeModel(
            api_key=settings.anthropic_api_key, model_name=claude_model_for(role.tier, settings)
        )
    return build_provider(settings)
