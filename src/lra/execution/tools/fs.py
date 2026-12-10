"""Filesystem tools: read / write / list / grep, scoped to the sandbox workspace."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

from lra.contracts.tools import ToolContext, ToolResult, ToolSpec
from lra.execution.paths import PathEscapeError, resolve_within
from lra.execution.tools.limits import MAX_TOOL_OUTPUT

_IGNORE_PARTS = {".git", "__pycache__", ".venv", "node_modules", ".mypy_cache", ".ruff_cache"}


def _ignored(path: Path) -> bool:
    return any(part in _IGNORE_PARTS for part in path.parts)


def _clip(text: str) -> str:
    return text if len(text) <= MAX_TOOL_OUTPUT else text[:MAX_TOOL_OUTPUT] + "\n…[truncated]"


def _confine(ctx: ToolContext, path: str) -> Path:
    """Resolve a model-supplied path inside the workspace; raise on an escape attempt."""
    return resolve_within(ctx.session.workdir, path)


class ReadFileTool:
    spec = ToolSpec(
        name="read_file",
        description="Read a UTF-8 text file at a path relative to the workspace root.",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    )

    async def run(self, arguments: dict[str, object], ctx: ToolContext) -> ToolResult:
        path = str(arguments.get("path", ""))
        try:
            _confine(ctx, path)
        except PathEscapeError as exc:
            return ToolResult.failure(str(exc))
        try:
            content = await ctx.session.read_file(path)
        except OSError as exc:
            return ToolResult.failure(f"cannot read {path!r}: {exc}")
        return ToolResult.success(_clip(content))


class WriteFileTool:
    spec = ToolSpec(
        name="write_file",
        description="Create or overwrite a UTF-8 text file (path relative to the workspace root).",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
        mutating=True,
    )

    async def run(self, arguments: dict[str, object], ctx: ToolContext) -> ToolResult:
        path = str(arguments.get("path", ""))
        content = arguments.get("content", "")
        if not isinstance(content, str):
            return ToolResult.failure("'content' must be a string")
        try:
            _confine(ctx, path)
        except PathEscapeError as exc:
            return ToolResult.failure(str(exc))
        try:
            await ctx.session.write_file(path, content)
        except OSError as exc:
            return ToolResult.failure(f"cannot write {path!r}: {exc}")
        return ToolResult.success(f"wrote {len(content)} bytes to {path}")


class ListFilesTool:
    spec = ToolSpec(
        name="list_files",
        description="List files under the workspace (optionally a subdirectory), ignoring noise.",
        parameters={
            "type": "object",
            "properties": {"subdir": {"type": "string"}},
        },
    )

    async def run(self, arguments: dict[str, object], ctx: ToolContext) -> ToolResult:
        subdir = str(arguments.get("subdir", "") or "")
        try:
            root = _confine(ctx, subdir)
        except PathEscapeError as exc:
            return ToolResult.failure(str(exc))

        def _walk() -> list[str]:
            found: list[str] = []
            for path in sorted(root.rglob("*")):
                if path.is_file() and not _ignored(path):
                    found.append(str(path.relative_to(ctx.session.workdir)))
                    if len(found) >= 2000:
                        break
            return found

        try:
            files = await asyncio.to_thread(_walk)
        except OSError as exc:
            return ToolResult.failure(str(exc))
        return ToolResult.success(_clip("\n".join(files)) if files else "(no files)")


class GrepTool:
    spec = ToolSpec(
        name="grep",
        description="Search file contents for a regular expression; returns path:line: text matches.",
        parameters={
            "type": "object",
            "properties": {"pattern": {"type": "string"}, "subdir": {"type": "string"}},
            "required": ["pattern"],
        },
    )

    async def run(self, arguments: dict[str, object], ctx: ToolContext) -> ToolResult:
        pattern = str(arguments.get("pattern", ""))
        subdir = str(arguments.get("subdir", "") or "")
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            return ToolResult.failure(f"bad regex: {exc}")
        try:
            root = _confine(ctx, subdir)
        except PathEscapeError as exc:
            return ToolResult.failure(str(exc))

        def _search() -> list[str]:
            hits: list[str] = []
            for path in sorted(root.rglob("*")):
                if not path.is_file() or _ignored(path):
                    continue
                try:
                    text = path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                for lineno, line in enumerate(text.splitlines(), start=1):
                    if regex.search(line):
                        rel = path.relative_to(ctx.session.workdir)
                        hits.append(f"{rel}:{lineno}: {line.strip()[:200]}")
                        if len(hits) >= 500:
                            return hits
            return hits

        hits = await asyncio.to_thread(_search)
        return ToolResult.success(_clip("\n".join(hits)) if hits else "(no matches)")
