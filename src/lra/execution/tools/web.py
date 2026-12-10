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
        egress_policy: EgressPolicy | None = None,
    ) -> None:
        self._api_key = api_key
        self._provider = provider
        self._client = client or httpx.AsyncClient(timeout=30.0)
        self._egress_policy = egress_policy

    def _endpoint(self) -> str:
        if self._provider == "tavily":
            return "https://api.tavily.com/search"
        return "https://api.exa.ai/search"

    async def run(self, arguments: dict[str, object], ctx: ToolContext) -> ToolResult:
        # The dispatcher's egress flag is per-tool; the host allow-list is per-destination, so it
        # must be checked here too or ``allow_egress=True`` means "any host we happen to call".
        endpoint = self._endpoint()
        if self._egress_policy is not None and not self._egress_policy.permits(endpoint):
            return ToolResult.failure(f"egress blocked by policy: {endpoint!r}")
        query = str(arguments.get("query", ""))
        raw_n = arguments.get("max_results", 5)
        n = raw_n if isinstance(raw_n, int) and raw_n > 0 else 5
        try:
            if self._provider == "tavily":
                resp = await self._client.post(
                    endpoint,
                    json={"api_key": self._api_key, "query": query, "max_results": n},
                )
            else:
                resp = await self._client.post(
                    endpoint,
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
        max_redirects: int = 5,
    ) -> None:
        # Redirects are followed by hand (below) so every hop is re-checked against the allow-list;
        # httpx's own ``follow_redirects`` only ever saw the first URL.
        self._client = client or httpx.AsyncClient(timeout=30.0, follow_redirects=False)
        self._egress_policy = egress_policy
        self._broker = broker
        self._max_redirects = max_redirects

    async def run(self, arguments: dict[str, object], ctx: ToolContext) -> ToolResult:
        url = str(arguments.get("url", ""))
        # Placeholders in caller-supplied headers are swapped for real secrets here, at the egress
        # boundary, so the model never holds a usable credential.
        raw_headers = arguments.get("headers")
        supplied: dict[str, str] = {}
        if isinstance(raw_headers, dict):
            supplied = {str(key): str(value) for key, value in raw_headers.items()}
        headers = supplied
        if self._broker is not None:
            headers = self._broker.resolve_headers(supplied)
        try:
            # Enforce the egress allow-list in code (default-deny) on the first URL AND on every
            # redirect target: an allow-listed host that 302s to evil.test is the classic bypass.
            current = url
            for _ in range(self._max_redirects + 1):
                if self._egress_policy is not None and not self._egress_policy.permits(current):
                    return ToolResult.failure(f"egress blocked by policy: {current!r}")
                resp = await self._client.get(current, headers=headers or None)
                if not resp.is_redirect:
                    break
                current = str(resp.headers.get("location", ""))
                if not current:
                    return ToolResult.failure("redirect without a Location header")
            else:
                return ToolResult.failure(f"too many redirects (>{self._max_redirects})")
            resp.raise_for_status()
            text = resp.text
        except httpx.HTTPError as exc:
            return ToolResult.failure(f"fetch_url failed: {exc}")
        return ToolResult.success(_html_to_text(text)[:MAX_TOOL_OUTPUT])


def _html_to_text(html: str) -> str:
    html = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", html)
    text = re.sub(r"(?s)<[^>]+>", " ", html)
    return re.sub(r"\s+", " ", text).strip()
