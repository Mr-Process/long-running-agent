"""Web tools: search + fetch — the agent's internet / deep-research capability.

Both are ``egress=True`` so they are blocked unless the dispatcher explicitly enables network
access (default-deny). Search supports Tavily and Exa (real APIs, real keys); fetch retrieves a
URL and reduces it to readable text. The deep-research *pattern* (many searches → fetch →
synthesize) is the Researcher sub-agent built on these primitives.
"""

from __future__ import annotations

import re
from typing import Literal

import httpx

from lra.contracts.tools import ToolContext, ToolResult, ToolSpec
from lra.execution.tools.limits import MAX_TOOL_OUTPUT
from lra.safety.egress import CredentialBroker, EgressPolicy

WebProvider = Literal["tavily", "exa"]


class WebSearchTool:
    spec = ToolSpec(
        name="web_search",
        description="Search the web; returns top results (title, url, snippet) for research.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer"},
            },
            "required": ["query"],
        },
        egress=True,
    )

    def __init__(
        self,
        *,
        api_key: str,
        provider: WebProvider = "tavily",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._provider = provider
        self._client = client or httpx.AsyncClient(timeout=30.0)

    async def run(self, arguments: dict[str, object], ctx: ToolContext) -> ToolResult:
        query = str(arguments.get("query", ""))
        raw_n = arguments.get("max_results", 5)
        n = raw_n if isinstance(raw_n, int) and raw_n > 0 else 5
        try:
            if self._provider == "tavily":
                resp = await self._client.post(
                    "https://api.tavily.com/search",
                    json={"api_key": self._api_key, "query": query, "max_results": n},
                )
            else:
                resp = await self._client.post(
                    "https://api.exa.ai/search",
                    headers={"x-api-key": self._api_key},
                    json={"query": query, "numResults": n},
                )
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPError as exc:
            return ToolResult.failure(f"web_search failed: {exc}")

        results = data.get("results", []) if isinstance(data, dict) else []
        lines: list[str] = []
        for item in results[:n]:
            if not isinstance(item, dict):
                continue
            title = item.get("title") or ""
            url = item.get("url") or ""
            snippet = item.get("content") or item.get("snippet") or item.get("text") or ""
            lines.append(f"- {title}\n  {url}\n  {str(snippet)[:300]}")
        body = "\n".join(lines) if lines else "(no results)"
        return ToolResult.success(body[:MAX_TOOL_OUTPUT])


class FetchUrlTool:
    spec = ToolSpec(
        name="fetch_url",
        description="Fetch a URL and return its readable text content (HTML stripped).",
        parameters={
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
        },
        egress=True,
    )

    def __init__(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        egress_policy: EgressPolicy | None = None,
        broker: CredentialBroker | None = None,
    ) -> None:
        self._client = client or httpx.AsyncClient(timeout=30.0, follow_redirects=True)
        self._egress_policy = egress_policy
        self._broker = broker

    async def run(self, arguments: dict[str, object], ctx: ToolContext) -> ToolResult:
        url = str(arguments.get("url", ""))
        # Enforce the egress allow-list in code (default-deny) before any network call.
        if self._egress_policy is not None and not self._egress_policy.permits(url):
            return ToolResult.failure(f"egress blocked by policy: {url!r}")
        headers: dict[str, str] = {}
        if self._broker is not None:
            headers = self._broker.resolve_headers(headers)
        try:
            resp = await self._client.get(url, headers=headers or None)
            resp.raise_for_status()
            text = resp.text
        except httpx.HTTPError as exc:
            return ToolResult.failure(f"fetch_url failed: {exc}")
        return ToolResult.success(_html_to_text(text)[:MAX_TOOL_OUTPUT])


def _html_to_text(html: str) -> str:
    html = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", html)
    text = re.sub(r"(?s)<[^>]+>", " ", html)
    return re.sub(r"\s+", " ", text).strip()
