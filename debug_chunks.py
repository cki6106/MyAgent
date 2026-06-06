"""Simulate exactly what _ingest_tts_token receives during streaming."""
import re
from harness.loop import _DELIM_RE, AgentHarness

harness = AgentHarness.__new__(AgentHarness)
harness.on_tts_token = None  # dry run

sentence = "안녕하세요! 반갑습니다. 저는 Aegis입니다.\n오늘 어떤 도움이 필요하신가요?"

# Simulate streaming LLM tokens — char-by-char worst case
for ch in sentence:
    # mimic _ingest_tts_token logic
    buffer = getattr(harness, "_tts_buffer", "")
    buffer += ch
    chunks = []
    while True:
        m = _DELIM_RE.search(buffer)
        if not m:
            break
        idx = m.start()
        chunk = buffer[:idx].strip()
        buffer = buffer[m.end():]
        if chunk:
            chunks.append(chunk)
    harness._tts_buffer = buffer
    if chunks:
        print(f"after {ch!r}: flushed chunks: {chunks}")

final = harness._tts_buffer.strip()
if final:
    print(f"flushed final: {final!r}")
