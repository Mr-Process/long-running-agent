"""Concrete tools + a default toolset factory."""

from lra.contracts.tools import Tool
from lra.execution.tools.fs import GrepTool, ListFilesTool, ReadFileTool, WriteFileTool
from lra.execution.tools.shell import ShellTool
from lra.execution.tools.web import FetchUrlTool, WebSearchTool


def default_local_tools() -> list[Tool]:
    """The non-egress tool set (file IO + shell) every mission gets by default."""
    return [ReadFileTool(), WriteFileTool(), ListFilesTool(), GrepTool(), ShellTool()]


__all__ = [
    "FetchUrlTool",
    "GrepTool",
    "ListFilesTool",
    "ReadFileTool",
    "ShellTool",
    "WebSearchTool",
    "WriteFileTool",
    "default_local_tools",
]
