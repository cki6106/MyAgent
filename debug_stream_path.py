"""Mirror harness.run() flow exactly: call non-stream, capture on_tts_token queue."""
import threading, time
from collections import deque

from harness.loop import AgentHarness, _DELIM_RE
from tts import init_tts, test_audio, TTSManager, enqueue_sync, AgentInfo

q = deque()

tts = init_tts()
manager = TTSManager(tts, timeout=5.0)

@dataclass
class AgentInfo:
    agent_id: str
    voice_style: str
    total_steps: int
    speed: float
    lang: str
    silence_duration: float = 0.3

def fake_on_tts(text: str):
    print(f"[on_tts] q={text!r}", flush=True)
    q.append(("token", text))

harness = AgentHarness(
    host="http://127.0.0.1:8080",
    model="gemma-4-e4b",
    api_key="",
    max_iterations=1,
    no_tts=False,
    stream=False,
)
harness.on_tts_token = fake_on_tts

def fake_call_stream(messages, tool_descriptors, on_token):
    echo = "안녕하세요! 반갑습니다. 저는 Aegis입니다.\n오늘 어떤 도움이 필요하신가요?"
    for ch in echo:
        print(f"[token {ch!r}]", end=" ", flush=True)
        on_token(ch)
    print()
    return echo, [], {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}

harness.client.call_stream = fake_call_stream  # type: ignore[attr-defined]
harness.stream = True

print("=== run_stream ===")
harness._run_stream([
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "안녕?"},
])

harness._flush_tts()
print("QUEUE:")
for item in q:
    print(" ", repr(item[1]))
