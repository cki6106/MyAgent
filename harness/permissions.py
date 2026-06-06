from __future__ import annotations

import json
import shlex
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List

PERM_READ = "read"
PERM_WORKSPACE = "workspace"
PERM_FULL = "full"

SAFE_READ_CMDS = {"ls", "cat", "grep", "find", "head", "tail", "wc", "diff", "echo"}
DANGEROUS_BASH_CMDS = {"rm", "kill", "shutdown", "reboot", "pip", "npm", "dd"}


@dataclass
class HookContext:
    tool_name: str
    tool_args: Dict[str, Any]
    result: str = ""


def classify_bash(cmd: str) -> str:
    parts = shlex.split(cmd.strip()) if cmd.strip() else []
    if not parts:
        return PERM_READ
    first = parts[0]
    if first in DANGEROUS_BASH_CMDS or "rm -" in cmd:
        return PERM_FULL
    if any(part == "sudo" or part.startswith("sudo=") for part in parts):
        return PERM_FULL
    if first in SAFE_READ_CMDS:
        return PERM_READ
    return PERM_WORKSPACE


def can_dispatch(required: str, current: str) -> bool:
    rank = {PERM_READ: 1, PERM_WORKSPACE: 2, PERM_FULL: 3}
    return rank[current] >= rank[required]


def fire_pre(ctx: HookContext, hooks: List[Callable[[HookContext], Any]]) -> str:
    for hook in hooks:
        result = hook(ctx)
        if result == "deny":
            raise PermissionError(f"{ctx.tool_name}: denied by hook")
    return "allow"


def fire_post(ctx: HookContext, hooks: List[Callable[[HookContext], None]]) -> None:
    for hook in hooks:
        hook(ctx)


class SessionLogger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "a", encoding="utf-8")

    def log(self, event: Dict[str, Any]) -> None:
        event["ts"] = time.time()
        self._file.write(json.dumps(event, ensure_ascii=False) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    @staticmethod
    def replay(path: str | Path) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        p = Path(path)
        if not p.exists():
            return events
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return events
