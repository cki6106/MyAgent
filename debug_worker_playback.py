"""Simulate harness stream: ingest tokens, flush, then replay via worker with aplay probe."""
import re, tempfile, os, subprocess, time, threading
from collections import deque
from dataclasses import dataclass
from typing import Optional
from supertonic import TTS

from harness.loop import _DELIM_RE, AgentHarness

# Real worker internals from tts.py
_STOP_SENTINEL = object()

@dataclass
class AgentInfo:
    agent_id: str
    voice_style: str
    total_steps: int
    speed: float
    lang: str
    silence_duration: float = 0.3

@dataclass
class TextToSpeech:
    text: str

@dataclass
class DataStream:
    agent_info: AgentInfo
    text_to_speech: TextToSpeech
    stream_id: int = 0

class _TmpQueue:
    def __init__(self):
        self._lock = threading.Lock()
        self._q = deque()
        self._cond = threading.Condition(self._lock)
    def put(self, item):
        with self._cond:
            self._q.append(item)
            self._cond.notify()
    def get(self):
        with self._cond:
            while not self._q:
                self._cond.wait()
            return self._q.popleft()

def _play_aplay_probe(path: str) -> dict:
    p = subprocess.run(["aplay", "-D", "default", "-q", path], capture_output=True, text=True)
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True,
        )
        file_duration = r.stdout.strip()
    except Exception as e:
        file_duration = f"ffprobe_err:{e}"
    return {"returncode": p.returncode, "path": path, "file_duration": file_duration,
            "stderr": p.stderr.strip()}

# build harness, but call real tts callback
tts = TTS()
style = tts.get_voice_style("F4")

recv = _TmpQueue()
results = []

def worker():
    while True:
        item = recv.get()
        if item is _STOP_SENTINEL:
            break
        text = item.text_to_speech.text
        agent = item.agent_info
        try:
            wav, meta = tts.synthesize(
                text,
                voice_style=style,
                total_steps=agent.total_steps,
                speed=agent.speed,
                lang=agent.lang,
                silence_duration=agent.silence_duration,
            )
            fd, path = tempfile.mkstemp(suffix=".wav", prefix=f"tts-s{getattr(item,'stream_id',0)}-")
            os.close(fd)
            tts.save_audio(wav, path)
            probe = _play_aplay_probe(path)
            results.append({"text": text, "probe": probe})
            os.remove(path)
        except Exception as e:
            results.append({"text": text, "error": repr(e)})

t = threading.Thread(target=worker, daemon=True)
t.start()

# harness-like ingestion
harness = AgentHarness.__new__(AgentHarness)
harness.on_tts_token = lambda text: recv.put(
    DataStream(agent_info=AgentInfo("local","F4",8,1.05,"ko"), text_to_speech=TextToSpeech(text=text), stream_id=len(results)+1)
)
harness._tts_buffer = ""

sentence = "안녕하세요! 반갑습니다. 저는 Aegis입니다.\n오늘 어떤 도움이 필요하신가요?"
for ch in sentence:
    token = ch
    harness._tts_buffer += token
    while True:
        m = _DELIM_RE.search(harness._tts_buffer)
        if not m:
            break
        idx = m.start()
        chunk = harness._tts_buffer[:idx].strip()
        harness._tts_buffer = harness._tts_buffer[m.end():]
        if chunk:
            harness.on_tts_token(chunk)

final = harness._tts_buffer.strip()
if final:
    harness.on_tts_token(final)

# ensure all played
for _ in range(200):
    time.sleep(0.05)
    if len(results) >= 4:
        break

recv.put(_STOP_SENTINEL)
t.join(timeout=20)

for i, r in enumerate(results, 1):
    if "error" in r:
        print(f"[{i}] ERROR {r['error']}")
    else:
        p = r["probe"]
        print(f"[{i}] {r['text']!r} -> rc={p['returncode']} stderr={p['stderr']} duration={p['file_duration']}s")
