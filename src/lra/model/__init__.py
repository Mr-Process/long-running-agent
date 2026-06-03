"""The pluggable model layer.

One ``ModelProvider`` interface, many backends. ``build_provider`` selects the concrete
backend from ``Settings.model_backend`` so the rest of the system never imports a specific LLM.

- ``stub``         -> StubModel (deterministic; tests/CI only, never shown as a real run)
- ``ollama``       -> local models, $0/offline                       (added in a later phase)
- ``openai_compat``-> free-tier cloud (Groq/Gemini/OpenRouter, ...)  (added in a later phase)
- ``claude``       -> Claude API / Agent SDK                          (added in a later phase)
"""

from __future__ import annotations

from lra.config import Settings, get_settings
from lra.contracts.model import ModelProvider
from lra.model.claude import ClaudeModel
from lra.model.failover import FailoverModel
from lra.model.openai_compat import OpenAICompatModel
from lra.model.stub import StubModel
from lra.model.tool_schemas import to_claude_tools, to_openai_tools


def build_provider(settings: Settings | None = None) -> ModelProvider:
    """Construct the configured model backend (the only place a concrete LLM is chosen)."""
    settings = settings or get_settings()
    backend = settings.model_backend

    if backend == "stub":
        return StubModel(model_name=settings.model_name)

    if backend == "ollama":
        # Ollama exposes an OpenAI-compatible API at <base>/v1; local, $0.
        return OpenAICompatModel(
            base_url=f"{settings.ollama_base_url.rstrip('/')}/v1",
            model_name=settings.model_name,
            api_key="ollama",  # Ollama ignores it but the OpenAI shape expects a bearer.
            label="ollama",
        )

    if backend == "openai_compat":
        if not settings.openai_base_url:
            raise ValueError("LRA_OPENAI_BASE_URL is required for the 'openai_compat' backend.")
        return OpenAICompatModel(
            base_url=settings.openai_base_url,
            model_name=settings.model_name,
            api_key=settings.openai_api_key,
        )

    if backend == "claude":
        if not settings.anthropic_api_key:
            raise ValueError("LRA_ANTHROPIC_API_KEY is required for the 'claude' backend.")
        return ClaudeModel(api_key=settings.anthropic_api_key, model_name=settings.model_name)

    raise ValueError(f"Unknown model backend: {backend!r}")


__all__ = [
    "ClaudeModel",
    "FailoverModel",
    "OpenAICompatModel",
    "StubModel",
    "build_provider",
    "to_claude_tools",
    "to_openai_tools",
]
