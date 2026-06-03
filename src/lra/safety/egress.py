"""Default-deny network egress + credential brokering.

The agent only ever holds placeholder tokens; the broker swaps in the real secret at the egress
boundary, so a hijacked agent exfiltrates useless placeholders. ``EgressPolicy`` enforces an
allow-list of hosts (default-deny). Together these are the network half of the safety boundary.
"""

from __future__ import annotations

from urllib.parse import urlparse

from pydantic import BaseModel, Field


class EgressPolicy(BaseModel):
    """Allow-list of permitted egress hosts (default-deny: empty = nothing allowed)."""

    allow_hosts: set[str] = Field(default_factory=set)

    def permits(self, url: str) -> bool:
        host = urlparse(url).hostname
        return host is not None and host in self.allow_hosts


class CredentialBroker:
    """Maps placeholder tokens to real secrets, injected only at egress."""

    def __init__(self) -> None:
        self._secrets: dict[str, str] = {}

    def register(self, placeholder: str, real_secret: str) -> None:
        """Bind a placeholder (which the agent may see) to a real secret (which it never sees)."""
        self._secrets[placeholder] = real_secret

    def resolve(self, value: str) -> str:
        """Replace any known placeholders in ``value`` with their real secrets."""
        for placeholder, secret in self._secrets.items():
            value = value.replace(placeholder, secret)
        return value

    def resolve_headers(self, headers: dict[str, str]) -> dict[str, str]:
        """Resolve placeholders across all header values (e.g. an Authorization header)."""
        return {key: self.resolve(val) for key, val in headers.items()}
