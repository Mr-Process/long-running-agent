"""File-ownership map — conflict prevention by single-writer-per-file (declare-then-ENFORCE).

The Planner assigns each file to one writer; the integration line ("lead") owns all unassigned
space. Ambiguous/shared files (build manifests, lockfiles, ``__init__.py``, conftest, settings,
migrations) are ALWAYS the lead's — they can never be handed to a parallel implementer. The map
is enforced at the git layer (``violations``) so a stray write fails loud rather than silently
corrupting a parallel slice; a writer that discovers it needs a foreign file files a
``LeaseRequest`` instead of writing.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

LEAD = "lead"

_SHARED_EXACT = {
    "pyproject.toml",
    "uv.lock",
    "poetry.lock",
    "package-lock.json",
    "yarn.lock",
    "go.mod",
    "go.sum",
    "cargo.toml",
    "cargo.lock",
}
_SHARED_BASENAMES = {"__init__.py", "conftest.py", "settings.py"}


def _normalize(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def is_shared(path: str) -> bool:
    """True if ``path`` is a shared/ambiguous file that must stay on the serial lead thread."""
    norm = _normalize(path)
    base = norm.rsplit("/", 1)[-1]
    return (
        norm in _SHARED_EXACT
        or base in _SHARED_BASENAMES
        or base.endswith(".lock")
        or "/migrations/" in f"/{norm}"
    )


class OwnershipViolation(BaseModel):
    """A write to a path the writer does not own."""

    path: str
    writer: str
    owner: str | None


class LeaseRequest(BaseModel):
    """A writer's request to (temporarily) own a file outside its declared write-set."""

    writer: str
    path: str
    reason: str


class FileOwnershipMap(BaseModel):
    """Maps file paths to their single permitted writer."""

    owners: dict[str, str] = Field(default_factory=dict)  # normalized path -> writer id

    def assign(self, path: str, writer: str) -> None:
        """Assign ``path`` to ``writer``. Shared files can only ever belong to the lead."""
        norm = _normalize(path)
        if is_shared(norm) and writer != LEAD:
            raise ValueError(f"shared file {norm!r} can only be owned by the lead")
        self.owners[norm] = writer

    def owner_of(self, path: str) -> str | None:
        return self.owners.get(_normalize(path))

    def permits(self, *, writer: str, path: str) -> bool:
        """Whether ``writer`` may write ``path`` under the single-writer-per-file invariant."""
        norm = _normalize(path)
        if is_shared(norm):
            return writer == LEAD
        owner = self.owners.get(norm)
        if owner is None:
            return writer == LEAD  # unassigned space belongs to the serial lead
        return writer == owner

    def violations(self, *, writer: str, paths: list[str]) -> list[OwnershipViolation]:
        """Return ownership violations for a set of changed ``paths`` by ``writer``."""
        out: list[OwnershipViolation] = []
        for path in paths:
            if not self.permits(writer=writer, path=path):
                out.append(
                    OwnershipViolation(
                        path=_normalize(path), writer=writer, owner=self.owner_of(path)
                    )
                )
        return out
