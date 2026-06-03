"""Content-addressed object store for large-blob spillover (claim-check pattern).

Big LLM/tool payloads are written here keyed by their sha256; only the key is journaled in the
durable history. ``LocalFileObjectStore`` is the $0/dev default; an S3 adapter implements the same
interface for production.
"""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Protocol, runtime_checkable


@runtime_checkable
class ObjectStore(Protocol):
    async def put(self, data: bytes) -> str:
        """Store ``data`` and return its content-addressed key."""
        ...

    async def get(self, key: str) -> bytes:
        """Fetch the bytes for ``key``."""
        ...


class LocalFileObjectStore(ObjectStore):
    """Stores blobs as files under ``root``, named by sha256 (immutable, dedup-friendly)."""

    def __init__(self, root: str = ".lra/objects") -> None:
        self._root = Path(root)

    async def put(self, data: bytes) -> str:
        key = hashlib.sha256(data).hexdigest()

        def _write() -> str:
            self._root.mkdir(parents=True, exist_ok=True)
            path = self._root / key
            if not path.exists():
                path.write_bytes(data)
            return key

        return await asyncio.to_thread(_write)

    async def get(self, key: str) -> bytes:
        def _read() -> bytes:
            return (self._root / key).read_bytes()

        return await asyncio.to_thread(_read)
