"""Data converter that installs the ClaimCheck payload codec.

Wiring the codec here means every workflow/activity payload is automatically offloaded to the
object store when large — keeping Temporal history bounded over a weeks-long run — transparently to
all workflow/activity code.
"""

from __future__ import annotations

import dataclasses

from temporalio.converter import DataConverter, default

from lra.durable.codec import ClaimCheckCodec


def build_data_converter(*, object_store_root: str = ".lra/objects") -> DataConverter:
    """Return the default DataConverter augmented with the ClaimCheck payload codec."""
    return dataclasses.replace(default(), payload_codec=ClaimCheckCodec(root=object_store_root))
