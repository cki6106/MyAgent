# AGENTS.md

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.

---

# Implementing Rules                                                                                                               
                                                                                                                                   
These rules must be followed during the implementation phase to ensure code quality, architectural integrity, and adherence to project patterns.

## 1. Code Integrity & Style
- **Match Existing Style:** Always match the indentation (spaces vs tabs), line endings, and naming conventions (snake_case vs camelCase) of the existing codebase.
- **No Speculative Abstractions:** Do not add "flexibility" or "configurability" that was not explicitly requested. Implement the minimum code required to solve the problem.
- **Surgical Precision:** When performing small edits, touch only the lines that must change. Do not "clean up" adjacent code unless instructed.
- **Type Safety:** Always include type hints for function signatures and class attributes in Python.

## 2. Implementation Workflow
- **Define Success First:** Before writing code, state the verifiable goal (e.g., "The agent should respond to 'hello' even if a previous task is cancelled").
- **Test-Driven Mindset:** If a bug is identified, the implementation is not complete until a reproduction test (or manual verification) passes.
- **Atomic Commits/Changes:** Each implementation step should result in a stable, runnable state.

## 3. Concurrency & Async Safety (Critical for HLA)
- **Avoid Blocking the Event Loop:** Never use synchronous, blocking I/O (like `print()`, `time.sleep()`, or synchronous `requests`) inside `async` functions. 
- **Respect Task Lifecycles:** When a task is cancelled, ensure all `finally` blocks execute to clean up resources (close files, reset state, etc.).
- **Prevent Deadlocks:** Never `await` a task within the same event loop iteration that is responsible for processing the signal that would allow that task to finish (e.g., awaiting a task in the WebSocket loop that is waiting for a WebSocket signal).
- **Use Timeouts:** Always wrap long-running external calls (LLM, TTS, API) in `asyncio.wait_for`.

## 4. Error Handling & Logging
- **Graceful Degradation:** Implement `try/except` blocks around external integrations (LLM, TTS, DB) to return meaningful error messages rather than crashing the kernel.
- **Minimalist Logging:** Use logs for critical state transitions and errors. Avoid heavy, frequent, or large-string synchronous `print` calls that can saturate stdout and block the event loop.

## 5. Memory & State Management
- **Immutable Snapshots:** When passing state to background tasks or LangGraph nodes, always pass a copy (e.g., `list(history)`) to prevent race conditions.
- **State Cleanup:** Always ensure that global registries (like `client_tasks` or `active_agents`) are cleaned up during `disconnect` or `task_finished` events.

## 6. Use uv instead of pip
- Use **uv** instead of pip



