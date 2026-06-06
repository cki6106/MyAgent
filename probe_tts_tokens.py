import sys
sys.path.insert(0, '/home/cki6106/Proj/MyAgent')
from harness.loop import AgentHarness

class DummyH(AgentHarness):
    def __init__(self):
        self.host = ""
        self.model = ""
        self.api_key = ""
        self.max_iterations = 1
        self.session_path = ""
        self.no_tts = True
        self.timeout = 10
        self.stream = False
        self.history = []
        self.session = None
        self.last_usage = {}
        self.client = None
        self.registry = None
        self.tool_descriptors = []
        self.pre_hooks = []
        self.post_hooks = []
        self.on_tts_token = None
        self._tts_buffer = ""
        self._tts_buffer_pending = None

h = DummyH()
h.on_tts_token = lambda text: print(f"[TT] {text!r}", flush=True)

full = "안녕하세요. 만나서 정말 반갑습니다."
print(f"[INPUT] {full!r}")
for ch in full:
    before_buf = h._tts_buffer
    before_pending = h._tts_buffer_pending
    h._ingest_tts_token(ch)
    print(f"  char={ch!r:6} buf={h._tts_buffer!r:30} pending={h._tts_buffer_pending!r}")

print("[FINAL_BUFFER]", repr(h._tts_buffer))
print("[FINAL_PENDING]", repr(h._tts_buffer_pending))
