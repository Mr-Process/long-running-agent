"""Observability: structured events for every cycle / model turn / tool call / verify / error."""

from lra.obs.events import TraceEvent, TraceRecorder, configure_logging, get_logger
from lra.obs.otel import agent_span

__all__ = ["TraceEvent", "TraceRecorder", "agent_span", "configure_logging", "get_logger"]
