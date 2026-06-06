# MPcoder Plan

## Goal
Build a minimal runnable agent harness from scratch under `/home/cki6106/Proj/MyAgent/`.

## Units
1. `harness/__init__.py`
2. `harness/types.py` — TokenUsage, AgentOutcome data
3. `harness/model.py` — `LLMClient` abstract base + `HttpLLMClient`
4. `harness/tools.py` — `ToolDef`, `ToolRegistry`
5. `harness/builtins.py` — read_file, write_file, edit_file, search_files, bash, git_status handlers
6. `harness/permissions.py` — `Permission`, `classify_bash`, `can_dispatch`
7. `harness/hooks.py` — `HookContext`, pre/post hook runners
8. `harness/persistence.py` — `SessionLogger`
9. `harness/context.py` — `maybe_compact`
10. `harness/prompt.py` — `assemble_system_prompt`, static scaffold
11. `harness/loop.py` — `AgentHarness`
12. `demo/main.py` — trivial TODO app
13. `demo/test_main.py` — sample project tests
14. `demo/run_demo.py` — e2e runner using fake LLM client
15. `tests/test_harness.py` — unit tests for harness packages

## Success criteria
- `pytest` passes.
- `python main.py "goal"` runs harness without TTS.
- `demo/run_demo.py` completes a run without network.
- All tool calls gated by permissions; FULL commands prompt approval.
- Context compaction triggers when messages exceed threshold.

## Behavior cases
- Normal: agent reads file, edits it, reports completion.
- Forbidden: bash `rm -rf /` blocked by permission + hook.
- Long: message list exceeds threshold => older messages summarized.
- No model: `HttpLLMClient` raises on missing server; tests use fake client.

## Deploys
None.
