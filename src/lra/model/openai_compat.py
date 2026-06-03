"""OpenAI-compatible model backend.

One adapter covers a large slice of the ecosystem because they all speak the OpenAI
`/chat/completions` shape: **Ollama** (local, `$0`, via its `/v1` endpoint), and free-tier/paid
clouds (Groq, Google Gemini's OpenAI-compat endpoint, OpenRouter, Together, ...). Real HTTP, real
usage, real cost from a configurable price table (set to 0 for local/free).
"""

from __future__ import annotations

import httpx

from lra.contracts.model import ModelMessage, ModelProvider, ToolCall, TurnResult, Usage


class OpenAICompatModel(ModelProvider):
    """A ``ModelProvider`` backed by any OpenAI-compatible chat-completions endpoint."""

    def __init__(
        self,
        *,
        base_url: str,
        model_name: str,
        api_key: str | None = None,
        price_in_per_mtok: float = 0.0,
        price_out_per_mtok: float = 0.0,
        timeout_s: float = 120.0,
        client: httpx.AsyncClient | None = None,
        label: str = "openai_compat",
    ) -> None:
        self.name = f"{label}:{model_name}"
        self._base_url = base_url.rstrip("/")
        self._model = model_name
        self._api_key = api_key
        self._price_in = price_in_per_mtok
        self._price_out = price_out_per_mtok
        self._client = client or httpx.AsyncClient(timeout=timeout_s)

    async def complete(
        self,
        messages: list[ModelMessage],
        *,
        tools: list[dict[str, object]] | None = None,
        max_tokens: int | None = None,
    ) -> TurnResult:
        payload: dict[str, object] = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if tools:
            payload["tools"] = tools
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}

        resp = await self._client.post(
            f"{self._base_url}/chat/completions", json=payload, headers=headers
        )
        resp.raise_for_status()
        data = resp.json()

        choice = data["choices"][0]
        message = choice.get("message", {})
        text = message.get("content") or ""
        tool_calls = _parse_tool_calls(message.get("tool_calls"))
        usage = data.get("usage") or {}

        return TurnResult(
            text=text,
            tool_calls=tool_calls,
            usage=Usage(
                input_tokens=int(usage.get("prompt_tokens", 0)),
                output_tokens=int(usage.get("completion_tokens", 0)),
                model=self._model,
            ),
            stop_reason=choice.get("finish_reason"),
        )

    def estimate_cost_usd(self, usage: Usage) -> float:
        return (
            usage.input_tokens / 1_000_000 * self._price_in
            + usage.output_tokens / 1_000_000 * self._price_out
        )


def _parse_tool_calls(raw: object) -> list[ToolCall]:
    """Map OpenAI ``tool_calls`` blocks to our ``ToolCall`` (arguments arrive as a JSON string)."""
    import json

    if not isinstance(raw, list):
        return []
    calls: list[ToolCall] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        fn = entry.get("function", {})
        args_raw = fn.get("arguments", "{}")
        try:
            arguments = json.loads(args_raw) if isinstance(args_raw, str) else dict(args_raw)
        except (ValueError, TypeError):
            arguments = {"_raw": args_raw}
        calls.append(
            ToolCall(id=str(entry.get("id", "")), name=str(fn.get("name", "")), arguments=arguments)
        )
    return calls
