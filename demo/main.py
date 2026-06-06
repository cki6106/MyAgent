from __future__ import annotations

from pathlib import Path


TODO_FILE = Path("TODO.md")


def read_todos() -> str:
    if not TODO_FILE.exists():
        return "No TODOs yet."
    return TODO_FILE.read_text(encoding="utf-8")


def add_todo(text: str) -> str:
    line = f"- [ ] {text}\n"
    TODO_FILE.parent.mkdir(parents=True, exist_ok=True)
    with TODO_FILE.open("a", encoding="utf-8") as f:
        f.write(line)
    return f"Added TODO: {text}"


if __name__ == "__main__":
    print(read_todos())
