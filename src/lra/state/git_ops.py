"""A thin, synchronous wrapper over the ``git`` CLI.

Kept deliberately small and dependency-free (no pygit2/dulwich): git itself is the durable
substrate, and shelling out to it is the most faithful, debuggable representation. Callers in
async code wrap these via ``asyncio.to_thread``.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


class GitError(RuntimeError):
    """A git command exited non-zero."""


def run_git(cwd: str | Path, *args: str, check: bool = True) -> str:
    """Run ``git <args>`` in ``cwd`` and return stdout (stripped)."""
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
    )
    if check and proc.returncode != 0:
        raise GitError(f"git {' '.join(args)} failed ({proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout.strip()


def is_repo(cwd: str | Path) -> bool:
    """True if ``cwd`` is inside a git work tree."""
    proc = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=str(cwd),
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0 and proc.stdout.strip() == "true"


def init_repo(
    cwd: str | Path,
    *,
    author_name: str = "LRA Agent",
    author_email: str = "agent@lra.local",
) -> None:
    """Initialize a repo at ``cwd`` (idempotent) and set a local identity so commits work."""
    path = Path(cwd)
    path.mkdir(parents=True, exist_ok=True)
    if not is_repo(path):
        run_git(path, "init", "-b", "main")
    run_git(path, "config", "user.name", author_name)
    run_git(path, "config", "user.email", author_email)
    run_git(path, "config", "commit.gpgsign", "false")


def has_commits(cwd: str | Path) -> bool:
    """True if the repo has at least one commit."""
    proc = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        cwd=str(cwd),
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def head_sha(cwd: str | Path) -> str:
    """Return the current HEAD sha, or '' if there are no commits yet."""
    if not has_commits(cwd):
        return ""
    return run_git(cwd, "rev-parse", "HEAD")


def commit_all(cwd: str | Path, message: str) -> str:
    """Stage everything and commit; return the resulting HEAD sha.

    If there is nothing to commit, this is a no-op that returns the current HEAD (so callers
    can treat "checkpoint with no changes" as benign and idempotent).

    Refuses to record a checkpoint that cannot be trusted as a restore point:

    * a merge/rebase in progress would make ``git add -A`` sweep conflict state into the commit;
    * an untracked file whose path is also tracked (case-folded collisions on macOS/Windows) would
      commit the wrong bytes under a known name.

    A refusal raises ``GitError`` rather than silently committing something a later resume would
    read as authoritative progress.
    """
    _assert_clean_checkpoint_state(cwd)
    run_git(cwd, "add", "-A")
    # `git commit` exits non-zero when the tree is clean; detect that and skip gracefully.
    proc = subprocess.run(
        ["git", "commit", "-m", message],
        cwd=str(cwd),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 and "nothing to commit" not in (proc.stdout + proc.stderr).lower():
        raise GitError(f"git commit failed ({proc.returncode}): {proc.stderr.strip()}")
    return head_sha(cwd)


def conflicting_state(cwd: str | Path) -> list[str]:
    """Return human-readable reasons a checkpoint commit would be unsafe (empty when clean)."""
    reasons: list[str] = []
    git_dir = Path(run_git(cwd, "rev-parse", "--absolute-git-dir"))
    for marker, label in (
        ("MERGE_HEAD", "merge in progress"),
        ("CHERRY_PICK_HEAD", "cherry-pick in progress"),
        ("REVERT_HEAD", "revert in progress"),
        ("rebase-merge", "rebase in progress"),
        ("rebase-apply", "rebase/am in progress"),
    ):
        if (git_dir / marker).exists():
            reasons.append(label)
    for line in run_git(cwd, "ls-files", "--unmerged").splitlines():
        if line.strip():
            reasons.append("unmerged paths present")
            break
    tracked = {p.casefold() for p in run_git(cwd, "ls-files").splitlines() if p.strip()}
    untracked = run_git(cwd, "ls-files", "--others", "--exclude-standard").splitlines()
    colliding = sorted(p for p in (u.strip() for u in untracked) if p and p.casefold() in tracked)
    if colliding:
        reasons.append(f"untracked files collide with tracked paths: {', '.join(colliding[:5])}")
    return reasons


def _assert_clean_checkpoint_state(cwd: str | Path) -> None:
    """Raise ``GitError`` if a checkpoint commit would capture an unsafe worktree state."""
    reasons = conflicting_state(cwd)
    if reasons:
        raise GitError(f"refusing to checkpoint: {'; '.join(reasons)}")


def list_branches(cwd: str | Path) -> list[str]:
    """Return local branch names (empty if no commits yet)."""
    if not has_commits(cwd):
        return []
    out = run_git(cwd, "branch", "--format=%(refname:short)")
    return [line.strip() for line in out.splitlines() if line.strip()]


def log_oneline(cwd: str | Path, n: int = 10) -> list[str]:
    """Return up to ``n`` recent commits as ``<short-sha> <subject>`` lines."""
    if not has_commits(cwd):
        return []
    out = run_git(cwd, "log", f"-{n}", "--pretty=format:%h %s")
    return [line for line in out.splitlines() if line.strip()]
