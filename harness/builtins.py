from __future__ import annotations

import shlex
import subprocess
from pathlib import Path
from typing import Any, Dict


def tool_read_file(args: Dict[str, Any]) -> str:
    try:
        key = "path" if "path" in args else "_path"
        return Path(args[key]).read_text(encoding="utf-8")
    except Exception as e:
        return f"Error: {e}"


def tool_write_file(args: Dict[str, Any]) -> str:
    try:
        key = "path" if "path" in args else "_path"
        content = args.get("content", "")
        Path(args[key]).write_text(content, encoding="utf-8")
        return f"Written {len(content)} chars to {args[key]}"
    except Exception as e:
        return f"Error: {e}"


def tool_edit_file(args: Dict[str, Any]) -> str:
    try:
        key = "path" if "path" in args else "_path"
        path = Path(args[key])
        text = path.read_text(encoding="utf-8")
        old = args["old_string"]
        if old not in text:
            return f"Error: old_string not found in {args[key]}"
        new_text = text.replace(old, args["new_string"], 1)
        path.write_text(new_text, encoding="utf-8")
        return f"Replaced 1 occurrence in {args[key]}"
    except Exception as e:
        return f"Error: {e}"


def tool_search_files(args: Dict[str, Any]) -> str:
    pattern = args.get("pattern", "")
    root = args.get("path", ".")
    try:
        res = subprocess.run(
            ["grep", "-rna", pattern, root],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return res.stdout.strip() or res.stderr.strip() or "No matches"
    except Exception as e:
        return f"Error: {e}"


def tool_bash(args: Dict[str, Any], timeout: int = 30) -> str:
    cmd = args.get("cmd", "")
    try:
        argv = shlex.split(cmd) if cmd.strip() else []
        if not argv:
            return "Error: empty command"
        res = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        out = res.stdout.strip()
        err = res.stderr.strip()
        return out or err or f"Executed (exit={res.returncode})"
    except subprocess.TimeoutExpired:
        return "Error: command timed out"
    except Exception as e:
        return f"Error: {e}"


def tool_git_status(_args: Dict[str, Any]) -> str:
    import subprocess
    try:
        res = subprocess.run(
            ["git", "status", "--short"],
            capture_output=True,
            text=True,
        )
        return res.stdout.strip() or "No changes"
    except Exception as e:
        return f"Error: {e}"
