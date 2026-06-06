from __future__ import annotations

import pytest


def test_classify_bash_read():
    from harness.permissions import classify_bash
    assert classify_bash("ls .") == "read"
    assert classify_bash("cat foo") == "read"


def test_classify_bash_dangerous():
    from harness.permissions import classify_bash
    assert classify_bash("rm -rf /") == "full"
    assert classify_bash("sudo apt install x") == "full"


def test_maybe_compact_noop():
    from harness.context import maybe_compact
    messages = [{"role": "system", "content": "hi"}, {"role": "user", "content": "pong"}]
    assert maybe_compact(messages) is messages


def test_maybe_compact_summarizes_older():
    from harness.context import maybe_compact
    messages = [{"role": "system", "content": "s"}] + [{"role": "user", "content": f"m{i}"} for i in range(20)]
    compacted = maybe_compact(messages, max_items=12)
    assert "[Summary" in compacted[1]["content"]
    assert len(compacted) <= 13


def test_hooks_pre_allow():
    from harness.permissions import HookContext, fire_pre, fire_post
    state = {}

    def hook(ctx):
        state["pre"] = ctx.tool_name
        return "allow"

    ctx = HookContext(tool_name="read", tool_args={})
    assert fire_pre(ctx, [hook]) == "allow"
    assert state["pre"] == "read"


def test_hooks_pre_deny():
    from harness.permissions import HookContext, fire_pre, fire_post

    def hook(ctx):
        return "deny"

    ctx = HookContext(tool_name="bash", tool_args={"cmd": "ls"})
    with pytest.raises(PermissionError, match="denied by hook"):
        fire_pre(ctx, [hook])


def test_hooks_post_runs():
    from harness.permissions import HookContext, fire_post
    state = {}

    def hook(ctx):
        state["post"] = ctx.tool_name

    ctx = HookContext(tool_name="edit", tool_args={}, result="ok")
    fire_post(ctx, [hook])
    assert state["post"] == "edit"


def test_subagent_preset_fetch():
    from harness.subagents import SubAgentRegistry
    spec = SubAgentRegistry.get("explore")
    assert spec.name == "explore"
    assert spec.tools == ("read_file", "search_files")
    assert spec.permission == "read"


def test_subagent_unknown_raises():
    from harness.subagents import SubAgentRegistry
    with pytest.raises(KeyError):
        SubAgentRegistry.get("not_real")


def test_bash_sudo_requires_full():
    from harness.permissions import classify_bash
    assert classify_bash("sudo pwd") == "full"


def test_bash_non_danger_defaults_workspace():
    from harness.permissions import classify_bash
    assert classify_bash("python script.py") == "workspace"
    assert classify_bash("cat README.md") == "read"
