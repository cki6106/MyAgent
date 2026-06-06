from __future__ import annotations

import json
from typing import Any, Dict, List

import httpx

from harness.permissions import SessionLogger


class LLMClient:
    def call(self, messages, tools):
        raise NotImplementedError

    def call_stream(self, messages, tools, on_token=None):
        raise NotImplementedError


class HttpLLMClient(LLMClient):
    def __init__(self, host: str, model: str, api_key: str, *, timeout: int = 600) -> None:
        self.host = host
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def call(self, messages, tools):
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                url = f"{self.host.rstrip('/')}/v1/chat/completions"
                headers: Dict[str, str] = {"Content-Type": "application/json"}
                if self.api_key:
                    headers["Authorization"] = f"Bearer {self.api_key}"
                payload: Dict[str, Any] = {"model": self.model, "messages": messages}
                if tools:
                    payload["tools"] = tools
                with httpx.Client(timeout=float(self.timeout)) as client:
                    resp = client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
                choice = data.get("choices", [{}])[0]
                message = choice.get("message", {})
                content = message.get("content", "") or ""
                tool_calls = message.get("tool_calls")
                usage = data.get("usage", {})
                if not content and not tool_calls:
                    raise RuntimeError("empty response from LLM")
                return content, tool_calls, usage
            except Exception as exc:
                last_exc = exc
        raise RuntimeError("LLM call failed") from last_exc

    def call_stream(self, messages, tools, on_token=None):
        url = f"{self.host.rstrip('/')}/v1/chat/completions"
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
        }
        if tools:
            payload["tools"] = tools
        with httpx.Client(timeout=float(self.timeout)) as client:
            with client.stream("POST", url, json=payload, headers=headers) as resp:
                resp.raise_for_status()
                content = ""
                usage = {}
                for line in resp.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data.strip() == "[DONE]":
                        break
                    try:
                        event = json.loads(data)
                    except Exception:
                        continue
                    delta = ((event.get("choices") or [{}])[0]).get("delta", {})
                    token = delta.get("content") or ""
                    if token:
                        content += token
                        if on_token:
                            on_token(token)
                    usage = event.get("usage", usage)
                if not content:
                    raise RuntimeError("empty stream response from LLM")
                return content, [], usage
