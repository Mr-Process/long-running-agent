"""Test-wide configuration.

Missions run model-generated commands in a container by default; the test suite has no Docker
daemon and drives a deterministic stub model against tmp workdirs, so it opts into host execution
explicitly here — the same switch an operator uses (``--insecure-local`` /
``LRA_ALLOW_INSECURE_LOCAL``). Tests that assert the container default construct their own
``Settings`` and override it.
"""

from __future__ import annotations

import os

os.environ.setdefault("LRA_ALLOW_INSECURE_LOCAL", "true")
