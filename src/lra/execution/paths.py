"""Workspace confinement helpers.

Every path the model can name — a file to read/write, a directory to list or grep — is resolved
through here first. A relative path is joined onto the workspace root and the result must still be
*inside* that root (``os.path.commonpath``), so ``../../etc/passwd`` or an absolute path is refused
with a clear error instead of escaping the sandbox.

This is defence in depth, not isolation: an argv the model controls can still walk out of the
workspace, which is why missions default to a container sandbox (see ``lra.execution.factory``).
"""

from __future__ import annotations

import os
from pathlib import Path


class PathEscapeError(ValueError):
    """A requested path resolved outside the workspace root."""


def workspace_root(workdir: str | Path) -> Path:
    """The canonical (symlink-resolved, absolute) root that ``resolve_within`` confines to."""
    return Path(os.path.realpath(workdir))


def resolve_within(workdir: str | Path, relpath: str) -> Path:
    """Return ``relpath`` resolved inside ``workdir``, or raise ``PathEscapeError``.

    The check is on the *resolved* path, so symlinks and ``..`` segments are caught too. The
    message is deliberately identical for "outside the workspace" and "does not exist" so the
    error cannot be used to probe the host filesystem.
    """
    root = workspace_root(workdir)
    candidate = str(relpath or ".")
    if os.path.isabs(candidate):
        raise PathEscapeError(
            f"path {relpath!r} is outside the workspace root (paths must be relative)"
        )
    target = Path(os.path.realpath(root / candidate))
    try:
        inside = os.path.commonpath([str(root), str(target)]) == str(root)
    except ValueError:  # different drives on Windows
        inside = False
    if not inside:
        raise PathEscapeError(f"path {relpath!r} is outside the workspace root")
    return target
