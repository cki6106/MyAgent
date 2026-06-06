import sys
sys.path.insert(0, '/home/cki6106/Proj/MyAgent')
from harness.loop import AgentHarness

class DummyHarness(AgentHarness):
    def __init__(self):
        pass

h = DummyHarness()
h.on_tts_token = lambda text: print(f"[TT] {text!r}", flush=True)

tokens = list("안녕하세요.")
for t in tokens:
    h._ingest_tts_token(t)
