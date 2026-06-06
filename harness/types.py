from __future__ import annotations

from dataclasses import dataclass

from harness.permissions import (
    HookContext,
    SessionLogger,
    classify_bash,
    can_dispatch,
    fire_pre,
    fire_post,
)
from harness.tools import ToolDef, ToolRegistry
from harness.context import maybe_compact
from harness.prompt import assemble_system_prompt
from harness.loop import AgentHarness


@dataclass
class SubAgentSpec:
    name: str
    permission: str
    tools: tuple[str, ...]
    system_prompt: str = ""
