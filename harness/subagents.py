from __future__ import annotations

from typing import Tuple

from harness.types import SubAgentSpec


class SubAgentRegistry:
    PRESETS: dict[str, SubAgentSpec] = {
        "explore": SubAgentSpec(
            name="explore",
            permission="read",
            tools=("read_file", "search_files"),
            system_prompt=(
                "You are EXPLORE. Read-only investigator. "
                "Search the codebase, report findings, never modify files."
            ),
        ),
        "general": SubAgentSpec(
            name="general",
            permission="workspace",
            tools=("read_file", "write_file", "edit_file", "bash", "search_files"),
            system_prompt=(
                "You are GENERAL. Full-practice engineering agent. "
                "Edit files, run commands, implement changes. Keep diffs minimal."
            ),
        ),
        "verify": SubAgentSpec(
            name="verify",
            permission="workspace",
            tools=("read_file", "bash", "search_files"),
            system_prompt=(
                "You are VERIFY. Confirmation agent. "
                "Run checks, tests, and grep for residuals. Report pass/fail only."
            ),
        ),
    }

    @classmethod
    def get(cls, name: str) -> SubAgentSpec:
        if name not in cls.PRESETS:
            raise KeyError(f"unknown archetype: {name}")
        return cls.PRESETS[name]
