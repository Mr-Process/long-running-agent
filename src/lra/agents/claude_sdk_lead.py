"""Lead engine via the Claude Agent SDK (optional).

The default Lead uses our provider-agnostic loop. When the ``claude`` extra + Claude auth are
available, this runs the Lead's work through the Claude Agent SDK's own agentic loop — with its
built-in tools and server-side compaction / context-editing / memory tool — which is the most
capable Lead. It's defensively coded (getattr) against SDK message-shape differences.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SdkRunResult:
    text: str
    session_id: str | None


class ClaudeSdkLead:
    """Runs a prompt through the Claude Agent SDK loop, collecting the final text + session id."""

    def __init__(
        self, *, model: str = "claude-sonnet-4-6", cwd: str | None = None, max_turns: int = 30
    ) -> None:
        self._model = model
        self._cwd = cwd
        self._max_turns = max_turns

    async def run(self, prompt: str) -> SdkRunResult:
        from claude_agent_sdk import ClaudeAgentOptions, query

        options = ClaudeAgentOptions(model=self._model, cwd=self._cwd, max_turns=self._max_turns)
        texts: list[str] = []
        session_id: str | None = None
        async for message in query(prompt=prompt, options=options):
            text = getattr(message, "text", None)
            if isinstance(text, str):
                texts.append(text)
            sid = getattr(message, "session_id", None)
            if isinstance(sid, str):
                session_id = sid
        return SdkRunResult(text="\n".join(texts), session_id=session_id)
