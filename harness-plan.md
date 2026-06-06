# Agent Harness Plan

Reference design for building a minimal agent harness — a fixed architecture that turns an LLM into an autonomous agent capable of iterative action.

## Source

Based on [agent-harness.txt](agent-harness.txt) which summarizes the video: https://www.youtube.com/watch?v=nWzXyjXCoCE

---

## 1. What is a Harness?

A harness is a **pre-wired architecture** that transforms a one-shot text generator into an autonomous agent. The model is the engine; the harness is the car.

**Key distinction from frameworks:**
- Frameworks (LangChain, LangGraph, CrewAI) provide building blocks that a human assembles
- A harness ships a working agent — a while loop, tool registry, and permission layer — where the human just provides the goal

---

## 2. Nine Essential Components

### 2.1 Core Operational

| Component | Purpose |
|-----------|---------|
| **While Loop** | Main engine: model reads prompt → picks tool → executes → observes result → repeats until done or max iterations |
| **Context Management** | Compacts history as it grows (summarize old, keep recent verbatim) to stay within token budget |

### 2.2 Tools & Agents

| Component | Purpose |
|-----------|---------|
| **Skills & Tools** | Tools = basic functions (read file, bash). Skills = higher-level organizational knowledge (markdown files loaded on demand) |
| **Tool Registry** | Dict mapping tool names to definitions (name, permissions, handler, description) |
| **Sub-Agent Management** | Spawn isolated workers for parallel or large tasks. Each has its own session, restricted tools, focused prompt. Pattern: spawn → restrict → collect |

### 2.3 Built-in Capabilities

| Component | Purpose |
|-----------|---------|
| **Built-in Skills** | Non-negotiables: file read/write/edit/search, bash, git operations, test runs, mcp connection |
| **Session Persistence** | Append-only log (JSON/Markdown) of all events. Enables crash recovery and session resume |

### 2.4 Prompting & Safety

| Component | Purpose |
|-----------|---------|
| **System Prompt Assembly** | Dynamic pipeline: load static parts first, then scan ancestor dirs for instruction files (AGENTS.md, CLAUDE.md, etc.) |
| **Lifecycle Hooks** | Pre-tool hooks (allow/deny/modify before execution). Post-tool hooks (audit after) |
| **Permissions & Safety** | Hierarchy: read-only → workspace → full access. Each tool declares minimum permission. Dynamic command classification (ls=read, rm=full). Interactive approvals for dangerous actions |

---

## 3. Implementation Blueprint

### 3.0 Project structure

build/
+-- harness/            # the package
|   +-- __init__.py
|   +-- loop.py         # 01 - while loop
|   +-- context.py      # 02 - context management
|   +-- tools.py        # 03 - skills and tools registry
|   +-- subagents.py    # 04 - sub-agent archetypes
|   +-- builtins.py     # 05 - built-in primitives
|   +-- persistence.py  # 06 - JSONL session
|   +-- prompt.py       # 07 - system prompt assembly
|   +-- hooks.py        # 08 - pre/post hooks
|   +-- permissions.py  # 09 - permissions and safety
|   +-- model.py        # mock + ahthropic adapter
+-- demo/               # target project
|   +-- AGENTS.md        # picked up by component 07
|   +-- main.py         # the file the agent edits
|   +-- test_main.py
|   +-- run_demo.py     # end-to-end runner
+-- tests/
    +-- test_harness.py # validates every component

### 3.1 Core Engine

```harness/loop.py : while loop, the engine: the model decides, the harness runs

def run(self, goal:str) -> str:
    system_prompt = assemble_system_prompt(self.cwd)
    messages = [{"role": "user", "content": goal}]
    
    for step in range(1, self.max_iterations + 1):
        messages = self.context.compact_if_needed(messages)
        response = self.model(system_prompt, messages, self.tools.descriptors())
        
        if response.get("stop_reason") == "end_turn"
            return response.get("text", "")
        
        result = self._dispatch_tool( response["tool_call"] )
        messages.append({"role": "tool", "content": f"tool_result: {result}"})
    
    return f"(stopped after {self.max_iterations} iterations)"
```

### 3.2 Context management

``` harness/context.py : Context management : keep the recent

@dataclass
class ContextManager:
    compact_threshold: int = 18
    keep_recent: int =4
    
    def compact_if_needed(self, messages: list[dict]) -> list[dict]:
        if len(messages) < self.compact_threshold:
            return messages
        older = messages[: -self.keep_recent]
        recent = messages[-self.keep_recent :]
        summary = self._summarize(older)
        return [summary] + recent
```

### 3.3 Tool Registry

``` harness/tools.py : the dispatch table

@dataclass
class Tool:
    name: str
    permissions: str # READ | WORKSPACE | FULL
    handler: Callable
    description: str = ""

class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, name, permission, handler, description=""):
        self._tools[name] = Tool(name, permission, handler, description )
        
    def get(self, name) : return self._tools.get(name)

    def descriptors(self) :
        return [{"name": t.name, "permission": t.permission,
                 "description": t.description} for t in self._tools.values()}
```

### 3.4 Sub-agent archetypes 

``` harness/subagents.py : 3 presets : explore, general , verify

class SubAgentRegistry:
    PRESETS = {
        "explore": SubAgentSpec(
            permission = Permission.READ_ONLY,
            tools=("read_file", "grep"),
            system_prompt="You are EXPLORE. You can only read.",
        ),
        "general": SubAgentSpec(
            permission = Permission.WORKSPACE,
            tools=("read_file", "write_file", "edit_file", "bash", "grep"),
            system_prompt="You are GENERAL. Get the work done.",        
        ),
        "verify": SubAgentSpec(
             permission = Permission.WORKSPACE,
            tools=("read_file", "bash", "grep"),
            system_prompt="You are VERIFY. Confirm a change with tests.",       
        ),
    }
```

### 3.5 Primitives

``` harness/subagents.py : the non-negotiable five : read, write, edit, bash, grep

def read_file(path: str) -> str:
    return Path(path).read_text()

def edit_file(path: str, find: str, replace: str) -> str:
    p = Path(path)
    text = p.read_text()
    if text.count(find) != 1:
        raise ValueError(f"text not unique in {path!r}")
    p.write_text(text.replace(find, replace, 1))
    return f"edited {path}: 1 replacement applied"

def bash(cmd: str, timeout: int =30) -> str:
    r = subprocess.run(cmd, shell=True, capture_output=True,
                        text=True, timeout=timeout)
    out = (r.stdout or "")[:8192]
    err = (r.stderr or "")[:8192]
    return f"exit_code={r.returncode}\n{out}{err}"
```

### 3.6 Session Memory

``` harness/persistence.py : JSONL session : append-olny, every event, one line, flushed on every write
    - `replay()` reconstructs full session from log
    - Multiple harness runs can share the same log
    - Survives process crashes

class Session:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
    
    def append(self, event: dict) -> None:
        line = json.dumps(event, ensure_ascii=False, default=str)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
    
    def replay(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(l) for l in
                self.path.read_text(encoding="utf-8").splitlines() if l.strip()]
```

### 3.7 System prompt assembly

``` harness/prompt.py : walk + stitch : static scaffold first, dynamic context after
    - Load static system prompt (core instructions, tool definitions)
    - Scan ancestor directories for `AGENTS.md`, `CLAUDE.md`, `.cursorrules`
    - Append found files in order (static first for cache compatibility)
    - Inject current tool descriptors and permission level

def assemble_system_prompt( cwd: str | Path, max_per_file: int = 4000, max_total: int = 12000 ) -> str:
    parts: list[str] = [STATIC_SCAFFOLD]
    total_dynamic = 0
    for directory in _walk_ancestors(Path(cwd)):
        for fname in INSTRUCTION_FILES:
            f = directory / fname
            if not f.exists():
                continue
            text = f.read_text()[:max_per_file]
            remaining = max_total - total_dynamic
            text =text[:remaining]
            parts.append(f"\n# {fname} (from {directory})\n{text}")
            total_dynamic += len(text)
    return "\n".join(parts)
```

### 3.8 Hooks

```harness/hooks.py : the extensibility seam : pre, post, allow, deny
    - Pre-tool: fire before execution, can block or modify the call
    - Post-tool: fire after, can audit/inspect but cannot undo
    - Used for enterprise integration, logging, custom safety checks

class Hooks:
    def __init__(self) -> None:
        self._pre: list[Callable[[HookContext], HookDecision]] = []
        self._post: list[Callable[[HookContext], None]] = []
    
    def add_pre(self, hook): self._pre.append(hook)
    def add_post(self, hook): self._post.append(hook)
    
    def fire_pre(self, ctx: HookContext) -> HookDecision:
        for hook in self._pre:
            if hook(ctx) == "deny":
                return "deny"
        return "allow"

    def fire_post(self, ctx: HookContext) -> None:
        for hook in self._post:
            hook(ctx)
```

### 3.9 Permission Model

```harness/permissions.py : 3-tier dynamic for bash : read, workspace, full

class Permission:
    READ_ONLY ="read"
    WORKSPACE = "workspace"
    FULL      = "full"

RANK = {Permission.READ_ONLY: 1, Permission.WORKSPACE: 2, Permission.FULL: 3}

_READ_CMDS   = {"ls", "cat", "head", "grep", "find", "wc", "echo", "tail", "diff", ...}
_DANGER_CMDS = {"rm", "sudo", "mv", "kill", "shutdown", "dd", ...}

def classify_bash(cmd: str) -> str:
    parts = shlex.split(cmd) if cmd else []
    if not parts:                   return Permission.READ_ONLY
    if parts[0] in _READ_CMDS:      return Permission.READ_ONLY
    if parts[0] in _DANGER_CMDS:    return Permission.FULL
    return Permission.WORKSPACE

def can_dispatch(required: str, current: str) -> bool:
    return RANK[current] >= RANK[required]
```

---

## 4. Design Decisions to Make

| Decision | Options | Notes |
|----------|---------|-------|
| Context compaction strategy | Summarize oldest | Or sliding window, or relevance-based |
| Sub-agent spawning | Process-based | Or thread-based, or separate harness instance |
| Permission enforcement | Static registry | Or dynamic per-command parsing (bash) |
| Session format | JSON lines | Or Markdown, or SQLite |
| Max iterations | 50-100 | Prevent infinite loops |

---

## 5. Known Gaps (from agent-harness.txt review)

- No error handling / retry logic for tool failures or API errors
- No token cost tracking
- No concrete code examples in source document
- Sub-agent and hook concepts described but not illustrated

---

## 6. Future Enhancements

- [ ] Implement context compaction with LLM-based summarization
- [ ] Add sub-agent spawning with tool restriction
- [ ] Implement interactive approval flow for FULL permission tools
- [ ] Add token cost accumulation and budget limits
- [ ] Add retry logic with exponential backoff for transient failures
- [ ] Support streaming tool output for long-running bash commands
- [ ] Add a dry-run mode that shows planned tool calls without executing
