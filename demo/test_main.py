from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def build_client(turns):
    class FakeClient:
        def __init__(self, turns):
            self.turns = list(turns)
            self.calls = []

        def call(self, messages, tools):
            result = self.turns[len(self.calls) % len(self.turns)]
            self.calls.append((messages, tools, result))
            return result

    return FakeClient(turns)


def test_demo_agent_writes_then_reads(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from harness.loop import AgentHarness
    from harness.tools import ToolDef, ToolRegistry
    from harness.permissions import PERM_READ, PERM_WORKSPACE
    from harness.builtins import tool_write_file, tool_read_file

    reg = ToolRegistry()
    reg.register(
        ToolDef(
            name="write",
            description="",
            permissions=PERM_WORKSPACE,
            handler=tool_write_file,
            params={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        )
    )
    reg.register(
        ToolDef(
            name="read",
            description="",
            permissions=PERM_READ,
            handler=tool_read_file,
            params={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        )
    )

    h = AgentHarness.__new__(AgentHarness)
    h.host = h.model = h.api_key = ""
    h.max_iterations = 2
    h.no_tts = True
    h.history = []
    h.session = type("S", (), {"log": lambda *a, **k: None, "close": lambda self: None})()
    h.pre_hooks = h.post_hooks = []
    h.registry = reg
    h.tool_descriptors = reg.descriptors()
    h.client = build_client([(None, [{"id": "1", "function": {"name": "write", "arguments": '{"path":"out.txt","content":"hi"}'}}], None)])

    h.run("write hi to out.txt")
    assert (tmp_path / "out.txt").read_text() == "hi"

