"""Structured logging + a trace recorder that streams to disk.

Every meaningful step emits a ``TraceEvent`` (cycle_started, llm_turn, tool_call, verify,
checkpoint, error, ...). Events go to structlog (human console or JSON) and are appended to a
JSONL trace on disk, so a run can be replayed/inspected without holding the whole history in
memory — this is what powers the "watch it think, act, and spend" view and the audit trail. A real
OpenTelemetry/Langfuse exporter plugs in behind the same recorder later.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import structlog
from pydantic import BaseModel, Field


def configure_logging(*, json_logs: bool = False) -> None:
    """Configure process-wide structlog output (console for dev, JSON for prod/ingest)."""
    renderer: Any = (
        structlog.processors.JSONRenderer()
        if json_logs
        else structlog.dev.ConsoleRenderer(colors=False)
    )
    processors: list[Any] = [
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        renderer,
    ]
    structlog.configure(processors=processors, cache_logger_on_first_use=True)


def get_logger(name: str = "lra") -> Any:
    """Return a bound structlog logger."""
    return structlog.get_logger(name)


class TraceEvent(BaseModel):
    """One observable step in a mission."""

    kind: str
    mission_id: str
    cycle_id: str = ""
    data: dict[str, object] = Field(default_factory=dict)


class TraceRecorder:
    """Collects ``TraceEvent``s, streams them to JSONL on disk, and mirrors them to structlog.

    A mission can run for thousands of cycles, so the in-memory list is bounded (``max_events``)
    and the durable record is the append-only ``trace_path`` file. Old events are dropped from
    memory only — they are already on disk, so a long run cannot grow without limit.
    """

    def __init__(
        self,
        *,
        logger_name: str = "lra",
        trace_path: str | Path | None = None,
        max_events: int = 2000,
    ) -> None:
        self._log = structlog.get_logger(logger_name)
        self.events: list[TraceEvent] = []
        self.trace_path = Path(trace_path) if trace_path is not None else None
        self._max_events = max(1, max_events)
        self._dropped = 0
        self._stream_error: str | None = None
        if self.trace_path is not None:
            # A trace is observability, not correctness: an unwritable path must not kill a mission.
            try:
                self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:  # pragma: no cover - depends on the filesystem
                self._stream_error = f"cannot create trace dir {self.trace_path.parent}: {exc}"
                self._log.warning(self._stream_error)

    def record(
        self, kind: str, *, mission_id: str, cycle_id: str = "", **data: object
    ) -> TraceEvent:
        event = TraceEvent(kind=kind, mission_id=mission_id, cycle_id=cycle_id, data=dict(data))
        self.events.append(event)
        if len(self.events) > self._max_events:
            overflow = len(self.events) - self._max_events
            del self.events[:overflow]
            self._dropped += overflow
        self._append_to_disk(event)
        self._log.info(kind, mission_id=mission_id, cycle_id=cycle_id, **data)
        return event

    def _append_to_disk(self, event: TraceEvent) -> None:
        """Append one event to the JSONL trace; a full disk must not kill the mission."""
        if self.trace_path is None:
            return
        try:
            with self.trace_path.open("a", encoding="utf-8") as fh:
                fh.write(event.model_dump_json() + "\n")
        except OSError as exc:  # pragma: no cover - depends on the filesystem
            if self._stream_error is None:
                self._stream_error = f"cannot append to trace {self.trace_path}: {exc}"
                self._log.warning(self._stream_error)

    @property
    def dropped_events(self) -> int:
        """How many events were evicted from memory (all of them are still on disk)."""
        return self._dropped

    def to_jsonl(self) -> str:
        """Serialize the trace as newline-delimited JSON.

        Reads back the on-disk trace when one is configured (the complete record), otherwise the
        in-memory buffer. Memory eviction never truncates the export.
        """
        if self.trace_path is not None:
            try:
                return self.trace_path.read_text(encoding="utf-8").rstrip("\n")
            except OSError:  # pragma: no cover - depends on the filesystem
                pass
        return "\n".join(event.model_dump_json() for event in self.events)
