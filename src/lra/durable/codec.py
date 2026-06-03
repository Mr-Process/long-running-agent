"""ClaimCheck payload codec for Temporal.

Over a weeks-long run the workflow journals thousands of LLM/tool steps; large payloads would
saturate Temporal's history. This codec offloads any payload above a threshold to the object store
and journals only a small pointer (the content-addressed key), reconstituting it on decode. Wire it
into a Temporal client/worker via ``DataConverter(payload_codec=ClaimCheckCodec())``.
"""

from __future__ import annotations

from collections.abc import Sequence

from temporalio.api.common.v1 import Payload
from temporalio.converter import PayloadCodec

from lra.persistence.object_store import LocalFileObjectStore, ObjectStore

_CLAIMCHECK_ENCODING = b"lra/claimcheck"
_DEFAULT_THRESHOLD = 32 * 1024  # 32 KiB


class ClaimCheckCodec(PayloadCodec):
    """Offloads large payloads to an object store, journaling only a pointer."""

    def __init__(
        self,
        store: ObjectStore | None = None,
        *,
        threshold_bytes: int = _DEFAULT_THRESHOLD,
        root: str = ".lra/objects",
    ) -> None:
        self._store = store or LocalFileObjectStore(root)
        self._threshold = threshold_bytes

    async def encode(self, payloads: Sequence[Payload]) -> list[Payload]:
        encoded: list[Payload] = []
        for payload in payloads:
            if len(payload.data) > self._threshold:
                key = await self._store.put(payload.data)
                original_encoding = payload.metadata.get("encoding", b"")
                encoded.append(
                    Payload(
                        metadata={
                            "encoding": _CLAIMCHECK_ENCODING,
                            "lra-orig-encoding": original_encoding,
                        },
                        data=key.encode("utf-8"),
                    )
                )
            else:
                encoded.append(payload)
        return encoded

    async def decode(self, payloads: Sequence[Payload]) -> list[Payload]:
        decoded: list[Payload] = []
        for payload in payloads:
            if payload.metadata.get("encoding") == _CLAIMCHECK_ENCODING:
                data = await self._store.get(payload.data.decode("utf-8"))
                original_encoding = payload.metadata.get("lra-orig-encoding", b"")
                decoded.append(Payload(metadata={"encoding": original_encoding}, data=data))
            else:
                decoded.append(payload)
        return decoded
