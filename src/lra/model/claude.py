"""Claude (Anthropic Messages API) model backend.

A direct, dependency-light adapter over the real Messages API: real generated text + tool-use,
real token usage (including prompt-cache read/write tokens), real cost from a per-model price
table. This is the single-turn ``ModelProvider``; the full agentic loop with Claude's built-in
tools is layered on top via the Claude Agent SDK in a later phase.
"""

from __future__ import annotations

import httpx

from lra.contracts.model import ModelMessage, ModelProvider, ToolCall, TurnResult, Usage

# USD per 1M tokens (input, output). Update as pricing changes; only used for the cost ledger.
# Unknown ids fall back to a conservative mid-tier price so a new model id never bills as $0.
_PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-4-8": (5.0, 25.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
}
_FALLBACK_PRICE: tuple[float, float] = (5.0, 25.0)


class ClaudeModel(ModelProvider):
    """A ``ModelProvider`` backed by Anthropic's Messages API."""

    ENDPOINT = "https://api.anthropic.com/v1/messages"
    API_VERSION = "2023-06-01"

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str,
        default_max_tokens: int = 4096,
        timeout_s: float = 300.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = f"claude:{model_name}"
        self._api_key = api_key
        self._model = model_name
        self._default_max_tokens = default_max_tokens
        self._client = client or httpx.AsyncClient(timeout=timeout_s)

    async def complete(
        self,
        messages: list[ModelMessage],
        *,
        tools: list[dict[str, object]] | None = None,
        max_tokens: int | None = None,
    ) -> TurnResult:
        # Anthropic takes the system prompt separately from the conversation turns.
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        conversation = [
            {"role": "assistant" if m.role == "assistant" else "user", "content": m.content}
            for m in messages
            if m.role != "system"
        ]
        payload: dict[str, object] = {
            "model": self._model,
            "max_tokens": max_tokens or self._default_max_tokens,
            "messages": conversation,
        }
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = tools

        resp = await self._client.post(
            self.ENDPOINT,
            json=payload,
            headers={
                "x-api-key": self._api_key,
                "anthropic-version": self.API_VERSION,
                "content-type": "application/json",
            },
        )
        resp.raise_for_status()
        data = resp.json()

        blocks = data.get("content", [])
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        tool_calls = [
            ToolCall(
                id=str(b.get("id", "")), name=str(b.get("name", "")), arguments=b.get("input", {})
            )
            for b in blocks
            if b.get("type") == "tool_use"
        ]
        usage = data.get("usage") or {}

        return TurnResult(
            text=text,
            tool_calls=tool_calls,
            usage=Usage(
                input_tokens=int(usage.get("input_tokens", 0)),
                output_tokens=int(usage.get("output_tokens", 0)),
                cache_read_input_tokens=int(usage.get("cache_read_input_tokens", 0)),
                cache_creation_input_tokens=int(usage.get("cache_creation_input_tokens", 0)),
                model=self._model,
            ),
            stop_reason=data.get("stop_reason"),
        )

    def estimate_cost_usd(self, usage: Usage) -> float:
        price_in, price_out = _PRICES.get(self._model, _FALLBACK_PRICE)
        # Cache reads are billed at a fraction of input; treat as input here for a conservative est.
        billable_input = usage.input_tokens + usage.cache_creation_input_tokens
        return billable_input / 1_000_000 * price_in + usage.output_tokens / 1_000_000 * price_out
