"""A small, cross-platform subprocess runner shared by the sandbox and the verifier.

Uses blocking ``subprocess.run`` in a worker thread (via ``asyncio.to_thread``) rather than the
asyncio subprocess API, to sidestep Windows event-loop subprocess quirks and to keep timeout
handling simple and identical everywhere. Never invokes a shell (argv list only).
"""

from __future__ import annotations

import asyncio
import os
import subprocess

from lra.contracts.sandbox import ExecResult

# Only these host variables reach a model-generated command. Everything else in ``os.environ``
# (API keys, tokens, cloud credentials) is a secret the agent must not be able to read out of its
# own environment -- the argv is model-written, so it can simply print them.
_BASE_ENV_KEYS = (
    "PATH",
    "HOME",
    "USERPROFILE",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "PATHEXT",
    "COMSPEC",
    "APPDATA",
    "LOCALAPPDATA",
)


def base_env(overrides: dict[str, str] | None = None) -> dict[str, str]:
    """The minimal environment a sandboxed command gets: a whitelist plus explicit overrides."""
    env = {key: os.environ[key] for key in _BASE_ENV_KEYS if key in os.environ}
    if overrides:
        env.update(overrides)
    return env


async def run_proc(
    argv: list[str],
    *,
    cwd: str,
    timeout_s: int = 600,
    env: dict[str, str] | None = None,
) -> ExecResult:
    """Run ``argv`` in ``cwd`` and return a real ``ExecResult`` (never raises on non-zero exit)."""

    # shortcut: a whitelist, not the whole host env, so a model-written argv cannot print the
    # operator's secrets. Upgrade when a tool legitimately needs more host variables.
    merged_env = base_env(env)

    def _run() -> ExecResult:
        try:
            completed = subprocess.run(
                argv,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=merged_env,
            )
            return ExecResult(
                exit_code=completed.returncode,
                stdout=completed.stdout or "",
                stderr=completed.stderr or "",
            )
        except subprocess.TimeoutExpired as exc:
            return ExecResult(
                exit_code=-1,
                stdout=exc.stdout or "" if isinstance(exc.stdout, str) else "",
                stderr=(exc.stderr or "" if isinstance(exc.stderr, str) else "") + "\n[timed out]",
                timed_out=True,
            )
        except FileNotFoundError as exc:
            return ExecResult(exit_code=127, stdout="", stderr=str(exc))

    return await asyncio.to_thread(_run)
