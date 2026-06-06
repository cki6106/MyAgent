from __future__ import annotations

import json
import time as _time
import datetime

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from harness.model import HttpLLMClient
from harness.permissions import SessionLogger, classify_bash, fire_pre, fire_post
from harness.tools import ToolDef, ToolRegistry

TTS_enabled = False

import re

_NON_ASCII_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FA6F"
    "\U0001FA70-\U0001FAFF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "\u200d"
    "\ufe0f"
    "]+",
    flags=re.UNICODE,
)

_DELIM_RE = re.compile(r"[.!?。！?？]\s*")

_TRIGGER_CHARS = set(".!?。！?？")
_TTS_MIN_CHUNK = 4


def strip_emoji(text: str) -> str:
    return _NON_ASCII_EMOJI_RE.sub("", text)


class AgentHarness:
    on_tts_token: Optional[Callable[[str], None]]
    _tts_buffer: str

    def __init__(
        self,
        host: str,
        model: str,
        api_key: str,
        *,
        max_iterations: int = 50,
        session_path: str = "agent_session.jsonl",
        no_tts: bool = True,
        timeout: int = 600,
        stream: bool = False,
    ) -> None:
        self.host = host
        self.model = model
        self.api_key = api_key
        self.max_iterations = max_iterations
        self.no_tts = no_tts
        self.timeout = timeout
        self.stream = stream
        self.history: List[Dict[str, Any]] = []
        self.session = SessionLogger(session_path)
        self.last_usage: Dict[str, Any] = {}
        self.client = HttpLLMClient(host, model, api_key, timeout=timeout)
        self.registry = self._build_registry()
        self.tool_descriptors = self.registry.descriptors()
        self.pre_hooks: List[Any] = []
        self.post_hooks: List[Any] = []
        self.on_tts_token = None
        self._tts_buffer = ""

    def close(self) -> None:
        self.session.close()

    def _strip_emoji(self, text: str) -> str:
        return _NON_ASCII_EMOJI_RE.sub("", text)

    def _flush_tts(self) -> None:
        if self.on_tts_token is None:
            return
        text = self._tts_buffer
        self._tts_buffer = ""
        cleaned = self._strip_emoji(text).strip()
        if cleaned:
            print(f"[TTS FLUSH] text={cleaned!r} len={len(cleaned)}", flush=True)
            try:
                self.on_tts_token(cleaned)
            except Exception:
                pass
    def _ingest_tts_token(self, token: str) -> None:
        if self.on_tts_token is None:
            return
        #if _NON_ASCII_EMOJI_RE.search(token):
        #    return
        token = _NON_ASCII_EMOJI_RE.sub("", token)
        self._tts_buffer += token
        while True:
            m = _DELIM_RE.search(self._tts_buffer)
            if not m:
                break
            chunk = self._strip_emoji(self._tts_buffer[:m.end()]).strip()
            self._tts_buffer = self._tts_buffer[m.end():]
            if not chunk:
                continue
            try:
                self.on_tts_token(chunk)
            except Exception:
                continue

    def _build_registry(self) -> ToolRegistry:
        from harness.builtins import (
            tool_bash,
            tool_edit_file,
            tool_git_status,
            tool_read_file,
            tool_search_files,
            tool_write_file,
        )
        reg = ToolRegistry()
        reg.register(
            ToolDef(
                name="read_file",
                description="Read the contents of a text file.",
                permissions="read",
                params={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
                handler=tool_read_file,
            )
        )
        reg.register(
            ToolDef(
                name="write_file",
                description="Write content to a file, creating or overwriting it.",
                permissions="workspace",
                params={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
                handler=tool_write_file,
            )
        )
        reg.register(
            ToolDef(
                name="edit_file",
                description="Replace the first occurrence of old_string with new_string in a file.",
                permissions="workspace",
                params={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_string": {"type": "string"},
                        "new_string": {"type": "string"},
                    },
                    "required": ["path", "old_string", "new_string"],
                },
                handler=tool_edit_file,
            )
        )
        reg.register(
            ToolDef(
                name="search_files",
                description="Recursively search for a pattern using grep.",
                permissions="read",
                params={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "path": {"type": "string"},
                    },
                    "required": ["pattern"],
                },
                handler=tool_search_files,
            )
        )
        reg.register(
            ToolDef(
                name="bash",
                description="Run a shell command and return stdout.",
                permissions="full",
                params={
                    "type": "object",
                    "properties": {"cmd": {"type": "string"}},
                    "required": ["cmd"],
                },
                handler=tool_bash,
            )
        )
        reg.register(
            ToolDef(
                name="git_status",
                description="Show git status (short format).",
                permissions="workspace",
                params={"type": "object", "properties": {}},
                handler=tool_git_status,
            )
        )
        return reg

    def _run_pre_hooks(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        modified = args
        for hook in self.pre_hooks:
            result = hook(name, modified)
            if result == "deny":
                raise PermissionError(f"{name}: denied by hook")
            if isinstance(result, dict) and "modified" in result:
                modified = result["modified"]
        return modified

    def _run_post_hooks(self, name: str, result: str) -> None:
        for hook in self.post_hooks:
            hook(name, {"result": result})

    def _execute_tool(self, tool_name: str, args: Dict[str, Any]) -> str:
        tool = self.registry.get(tool_name)
        args = self._run_pre_hooks(tool_name, args)

        if tool_name == "bash":
            level = classify_bash(args.get("cmd", ""))
            if level == "full":
                print(f"\n[Permission] Bash command requires full access: {args.get('cmd', '')}")
                try:
                    ans = input("Approve? [y/N]: ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    return "Denied"
                if ans not in ("y", "yes"):
                    return "Denied by user"

        result = tool.handler(args)

        self._run_post_hooks(tool_name, result)
        return result

    def _run_stream(self, messages: List[Dict[str, Any]]) -> tuple[str, list, Dict[str, Any]]:
        tokens: list[str] = []

        def on_token(token: str) -> None:
            # actual printing of stream token ....
            print(token, end="", flush=True)
            tokens.append(token)
            self._ingest_tts_token(token)

        content, tool_calls, usage = self.client.call_stream(
            messages,
            self.tool_descriptors,
            on_token=on_token,
        )
        self._flush_tts()
        if tokens and not content:
            content = "".join(tokens)
        if tokens:
            print()
        return content, tool_calls, usage

    def run(self, goal: str) -> str:
        self._pre_dialog_pending = None
        from harness.context import maybe_compact
        from harness.prompt import assemble_system_prompt

        system_prompt = assemble_system_prompt(Path.cwd(), self.tool_descriptors)
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": goal},
        ]
        self.history = [{"role": "user", "content": goal}]
        self.session.log({"type": "start", "goal": goal})

        for i in range(self.max_iterations):
            messages = maybe_compact(messages)
            try:
                #self.session.log({"type": "llm_start", "ts": _time.time()})
                #s_time = _time.time()
                
                if getattr(self, "stream", False):
                    content, tool_calls, usage = self._run_stream(messages)
                else:
                    content, tool_calls, usage = self.client.call(messages, self.tool_descriptors)
                
                #self.session.log({"type": "llm_end","ts": _time.time(), "tool_calls": bool(tool_calls),})
                #e_time = _time.time()
                #printLLMtime(s_time, e_time)

            except Exception as exc:
                self.session.log({"type": "error", "error": str(exc)})
                return f"[Harness] LLM call failed: {exc}"
            self.last_usage = usage

            if tool_calls:
                msg: Dict[str, Any] = {"role": "assistant"}
                if content:
                    msg["content"] = content
                msg["tool_calls"] = tool_calls
                messages.append(msg)

                for tc in tool_calls:
                    tid = tc.get("id", "")
                    fn = tc.get("function", {})
                    name = fn.get("name", "")
                    raw_args = fn.get("arguments", "{}")
                    try:
                        args = json.loads(raw_args)
                    except Exception:
                        args = {}

                    self.session.log({"type": "tool_call", "name": name, "args": args})
                    result = self._execute_tool(name, args)
                    self.session.log({"type": "tool_result", "name": name, "result": result})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tid,
                            "content": str(result),
                        }
                    )
                continue

            if content:
                self.session.log({"type": "assistant", "content": content})
            return content

        self.session.close()
        return (
            f"[Harness] Stopped after {self.max_iterations} iterations without reaching a final answer. "
            "Check the session log for the full trace."
        )
