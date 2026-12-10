"""Central configuration.

A single ``Settings`` object, populated from environment variables (prefix ``LRA_``)
and an optional ``.env`` file. Nothing in the codebase reads ``os.environ`` directly;
everything goes through here so configuration is one auditable surface.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ModelBackend = Literal["stub", "ollama", "openai_compat", "claude"]


class Settings(BaseSettings):
    """Runtime configuration for an LRA deployment.

    The defaults are chosen so the system runs at ``$0`` out of the box: the ``stub``
    model backend needs no network, and local SQLite/filesystem stores need no server.
    """

    model_config = SettingsConfigDict(env_prefix="LRA_", env_file=".env", extra="ignore")

    # --- Model layer (pluggable; see src/lra/model/) ---------------------------------
    model_backend: ModelBackend = "stub"
    model_name: str = "stub-1"
    # Local Ollama (truly $0, offline).
    ollama_base_url: str = "http://localhost:11434"
    # Any OpenAI-compatible endpoint (free-tier cloud: Groq / Gemini / OpenRouter, ...).
    openai_base_url: str | None = None
    openai_api_key: str | None = None
    # Claude (paid API key, or Agent SDK via a Pro/Max subscription).
    anthropic_api_key: str | None = None
    # Concrete model id per role tier. Kept configurable because provider model ids change:
    # a hardcoded speculative id fails every call with a 404 instead of degrading gracefully.
    claude_opus_model: str = "claude-opus-4-8"
    claude_sonnet_model: str = "claude-sonnet-4-6"
    claude_haiku_model: str = "claude-haiku-4-5"

    # --- Durable control plane (Temporal) --------------------------------------------
    temporal_address: str = "localhost:7233"
    temporal_namespace: str = "default"
    task_queue: str = "lra-mission"

    # --- Persistence -----------------------------------------------------------------
    # If unset, local SQLite + filesystem stores are used (zero-infra default).
    postgres_dsn: str | None = None
    workspace_root: str = ".lra/workspaces"
    object_store_root: str = ".lra/objects"

    # --- Execution isolation ---------------------------------------------------------
    # Commands run on the host by default ONLY when this is enabled (or the CLI is given
    # ``--insecure-local``). Without it, missions require a container sandbox.
    allow_insecure_local: bool = False
    sandbox_image: str = "python:3.12-slim"

    # --- Governor (pre-emptive cost / loop guards) -----------------------------------
    budget_usd_ceiling: float = 10.0
    max_cycles: int = 1000
    max_turns_per_cycle: int = 8
    stall_limit: int = 5  # consecutive non-progressing cycles before forced re-plan

    # --- Observability ---------------------------------------------------------------
    # Cap the events held in memory; the full trace always streams to .lra/trace.jsonl.
    trace_max_events: int = 2000
    cost_ledger_max_entries: int = 5000
    langfuse_host: str | None = None
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings (cached)."""
    return Settings()
