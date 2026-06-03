"""Provider failover (AI-gateway resilience).

Wraps an ordered list of providers; on an error from one (rate limit, 5xx, outage) it falls
through to the next. Industry LLM uptime is ~99.5%, so a multi-day run will hit outages — this
keeps the agent moving by failing over to a backup model.
"""

from __future__ import annotations

from lra.contracts.model import ModelMessage, ModelProvider, TurnResult, Usage


class FailoverModel(ModelProvider):
    """Try providers in order; return the first success, raise only if all fail."""

    def __init__(self, providers: list[ModelProvider]) -> None:
        if not providers:
            raise ValueError("FailoverModel needs at least one provider")
        self._providers = providers
        self.name = "failover:" + ",".join(p.name for p in providers)

    async def complete(
        self,
        messages: list[ModelMessage],
        *,
        tools: list[dict[str, object]] | None = None,
        max_tokens: int | None = None,
    ) -> TurnResult:
        last_error: Exception | None = None
        for provider in self._providers:
            try:
                return await provider.complete(messages, tools=tools, max_tokens=max_tokens)
            except Exception as exc:  # noqa: BLE001 - any failure means try the next provider
                last_error = exc
        raise last_error if last_error is not None else RuntimeError("no providers")

    def estimate_cost_usd(self, usage: Usage) -> float:
        return self._providers[0].estimate_cost_usd(usage)
