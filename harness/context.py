from __future__ import annotations

from typing import Any, Dict, List


def maybe_compact(
    messages: List[Dict[str, Any]], max_items: int = 50
) -> List[Dict[str, Any]]:
    if len(messages) <= max_items:
        return messages
    system = messages[0].copy()
    content = system.get("content", "")
    if isinstance(content, str):
        content = content.rstrip()
        system["content"] = f"{content}\n\nSummary of earlier conversation omitted for brevity."
    recent = messages[-(max_items - 1):]
    return [system] + recent
