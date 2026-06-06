#!/usr/bin/env python3
"""
MCP Server Scaffold for Agent Harness
--------------------------------------
Exposes file operations, bash execution, and workspace state via the 
Model Context Protocol (MCP). Designed to be run with stdio transport.

Usage:
  pip install -r requirements.txt  # or `uv add mcp`
  python mcp_server.py
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any, Dict

from mcp.server import Server
from mcp.types import TextContent, ResourceContents

# Initialize the MCP server
server = Server(
    name="agent-harness-mcp",
    description="Exposes harness tools and workspace state via MCP.",
)


# ===========================================================================
# Tools
# ===========================================================================
@server.tool()
async def read_file(path: str) -> TextContent:
    """Read the contents of a text file."""
    try:
        content = Path(path).read_text(encoding="utf-8")
        return TextContent(text=content)
    except Exception as e:
        return TextContent(text=f"⚠️ Error reading file: {e}")


@server.tool()
async def write_file(path: str, content: str) -> TextContent:
    """Write content to a file, creating or overwriting it."""
    try:
        Path(path).write_text(content, encoding="utf-8")
        return TextContent(text=f"✅ Successfully wrote to {path}")
    except Exception as e:
        return TextContent(text=f"⚠️ Error writing file: {e}")


@server.tool()
async def edit_file(path: str, old_string: str, new_string: str) -> TextContent:
    """Replace the first occurrence of old_string with new_string in a file."""
    try:
        p = Path(path)
        content = p.read_text(encoding="utf-8")
        if old_string not in content:
            return TextContent(text=f"⚠️ String not found in {path}")
        new_content = content.replace(old_string, new_string, 1)
        p.write_text(new_content, encoding="utf-8")
        return TextContent(text=f"✅ Successfully edited {path}")
    except Exception as e:
        return TextContent(text=f"⚠️ Error editing file: {e}")


@server.tool()
async def search_files(pattern: str, path: str = ".") -> TextContent:
    """Recursively search for a pattern using grep."""
    try:
        result = subprocess.run(
            ["grep", "-r", "-n", "--include=*", pattern, path],
            capture_output=True,
            text=True,
            timeout=15,
        )
        output = result.stdout.strip() or "No matches found."
        return TextContent(text=output)
    except subprocess.TimeoutExpired:
        return TextContent(text="⚠️ Search timed out.")
    except Exception as e:
        return TextContent(text=f"⚠️ Error searching: {e}")


@server.tool()
async def bash(cmd: str) -> TextContent:
    """Run a shell command and return stdout."""
    try:
        result = subprocess.run(
            cmd, shell=True, capture_output=True, text=True, timeout=60
        )
        return TextContent(text=result.stdout.rstrip() or result.stderr.rstrip())
    except subprocess.TimeoutExpired:
        return TextContent(text="⚠️ Command timed out.")
    except Exception as e:
        return TextContent(text=f"⚠️ Bash error: {e}")


@server.tool()
async def git_status() -> TextContent:
    """Show git status (short format)."""
    try:
        result = subprocess.run(
            ["git", "status", "--short"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return TextContent(text=result.stdout.strip() or "Not a git repository.")
    except Exception as e:
        return TextContent(text=f"⚠️ Git error: {e}")


# ===========================================================================
# Resources
# ===========================================================================
@server.resource("workspace://root")
async def get_workspace_root() -> ResourceContents:
    """Provides the current working directory and file tree (first 50 files)."""
    cwd = Path.cwd()
    files = [str(p.relative_to(cwd)) for p in cwd.iterdir() if p.is_file()][:50]
    tree = "\n".join(files) if files else "(empty)"
    return TextContent(text=f"📂 Root: {cwd}\n\nFiles:\n{tree}")


@server.resource("harness://config")
async def get_harness_config() -> ResourceContents:
    """Provides current harness environment configuration."""
    env_vars = {k: v for k, v in os.environ.items() if k.startswith(("PYTHON", "MODEL", "API", "HOST"))}
    return TextContent(text=f"🔧 Environment Config:\n{env_vars if env_vars else '(none)'}")


# ===========================================================================
# Main Entry Point
# ===========================================================================
if __name__ == "__main__":
    import asyncio
    # MCP servers communicate via stdio by default
    asyncio.run(server.run())
