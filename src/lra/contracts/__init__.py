"""Plane-crossing contracts.

These ``Protocol`` definitions are the seams that keep the system swappable: the durable
spine depends only on these interfaces, never on a concrete model/sandbox/store. That is
what lets the model layer flip between stub / Ollama / free-tier / Claude with one config
line, and what makes the same architecture work across domains via a custom ``Verifier``.
"""

from lra.contracts.mission import Mission, MissionSpec
from lra.contracts.model import (
    ModelMessage,
    ModelProvider,
    ToolCall,
    TurnResult,
    Usage,
)
from lra.contracts.sandbox import ExecResult, Sandbox, SandboxSession, Snapshot
from lra.contracts.state import (
    Checklist,
    ChecklistItem,
    Checkpoint,
    DecisionRecord,
    DurableState,
    EventRecord,
    SituationSnapshot,
)
from lra.contracts.verify import Check, CheckResult, VerificationResult, Verifier

__all__ = [
    "Check",
    "CheckResult",
    "Checklist",
    "ChecklistItem",
    "Checkpoint",
    "DecisionRecord",
    "DurableState",
    "EventRecord",
    "ExecResult",
    "Mission",
    "MissionSpec",
    "ModelMessage",
    "ModelProvider",
    "Sandbox",
    "SandboxSession",
    "SituationSnapshot",
    "Snapshot",
    "ToolCall",
    "TurnResult",
    "Usage",
    "VerificationResult",
    "Verifier",
]
