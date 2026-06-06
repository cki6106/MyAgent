"""Minimal Supertonic TTS test with async pipeline."""
import os
import time
import threading
import sounddevice as sd
import numpy as np
from collections import deque
from dataclasses import dataclass
from typing import Optional

from supertonic import TTS


# ─── Data Models ───────────────────────────────────────────────

@dataclass
class AgentInfo:
    agent_id: str
    voice_style: str  # e.g. "F4"
    total_steps: int  # 5-12
    speed: float  # 0.7 - 2.0
    lang: str  # "ko", "en", "na"
    silence_duration: float = 0.3  # silence between chunks in seconds


@dataclass
class TextToSpeech:
    text: str


@dataclass
class DataStream:
    agent_info: AgentInfo
    text_to_speech: TextToSpeech
    stream_id: int = 0  # monotonic stream counter


# Sentinel value to signal worker shutdown.
_STOP_SENTINEL = object()


# ─── QueueBuffer ───────────────────────────────────────────────

class QueueBuffer:
    """Thread-safe FIFO with mutex, stats tracking, send/receive."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._queue: deque = deque()
        self._stream_counter: int = 0
        self.current_stream_count: int = 0
        self.max_stream_count: int = 0
        self.max_tts_size: int = 0
        self.total_tts_size: int = 0
        self.max_total_tts_size: int = 0
        self.total_streams: int = 0

    def send(self, data_stream: DataStream | object) -> None:
        with self._not_empty:
            if data_stream is _STOP_SENTINEL:
                self._queue.append(data_stream)
                self._not_empty.notify_all()
                return
            self.current_stream_count += 1
            if self.current_stream_count > self.max_stream_count:
                self.max_stream_count = self.current_stream_count
            tts_len = len(data_stream.text_to_speech.text)
            if tts_len > self.max_tts_size:
                self.max_tts_size = tts_len
            self.total_tts_size += tts_len
            self._queue.append(data_stream)
            self._stream_counter += 1
            self.total_streams += 1
            data_stream.stream_id = self._stream_counter
            self._not_empty.notify_all()

    def receive(self) -> object:
        with self._not_empty:
            while not self._queue:
                self._not_empty.wait()
            item = self._queue.popleft()
            if item is _STOP_SENTINEL:
                return item
            stream: DataStream = item
            self.current_stream_count -= 1
            if self.current_stream_count == 0:
                if self.total_tts_size > self.max_total_tts_size:
                    self.max_total_tts_size = self.total_tts_size
                self.total_tts_size = 0
            return stream

    def flush_queue_buffer(self) -> None:
        return None

    def get_stats(self) -> dict:
        with self._not_empty:
            return {
                "current_stream_count": self.current_stream_count,
                "max_stream_count": self.max_stream_count,
                "total_streams": self.total_streams,
                "max_tts_size": self.max_tts_size,
                "total_tts_size": self.total_tts_size,
                "max_total_tts_size": self.max_total_tts_size,
                "pending_count": len(self._queue),
            }


# ─── Sentence Splitter ─────────────────────────────────────────

import re

_SENTENCE_ENDERS = r'[.!?。！?？]'


def split_sentences(text: str, silence_duration: float, sr: int = 44100) -> list[tuple[str, float]]:
    """Split text into sentences by punctuation."""
    parts = re.split(f'({_SENTENCE_ENDERS})', text)
    sentences: list[tuple[str, float]] = []
    i = 0
    while i < len(parts):
        chunk = parts[i].strip()
        if i + 1 < len(parts):
            if chunk:
                sentences.append((chunk + parts[i + 1], silence_duration))
            i += 2
        else:
            if chunk:
                sentences.append((chunk, 0.0))
            i += 1
    return [(s, sd) for s, sd in sentences if s]


# ─── TTSManager ────────────────────────────────────────────────

class TTSManager:
    """Orchestrates queue buffer + sync worker thread + lifecycle."""

    def __init__(self, tts: TTS, timeout: float = 60.0) -> None:
        self.tts = tts
        self.buffer = QueueBuffer()
        self.worker: Optional[threading.Thread] = None
        self.timeout = timeout
        self._worker_lock = threading.Lock()

    def start_worker(self) -> None:
        with self._worker_lock:
            if self.worker is not None and self.worker.is_alive():
                return
            self.worker = threading.Thread(target=self._tts_worker_loop)
            self.worker.start()

    def run_worker_once(self) -> None:
        raise NotImplementedError("run_worker_once is removed; use enqueue() instead")

    def _tts_worker_loop(self) -> None:
        while True:
            item = self.buffer.receive()
            if item is _STOP_SENTINEL:
                break
            stream: DataStream = item
            text = stream.text_to_speech.text
            agent_info = stream.agent_info

            try:
                wav, duration = self.tts.synthesize(
                    text,
                    voice_style=self.tts.get_voice_style(agent_info.voice_style),
                    total_steps=agent_info.total_steps,
                    speed=agent_info.speed,
                    lang=agent_info.lang,
                    silence_duration=agent_info.silence_duration,
                )
                print(f"[worker] playing stream {stream.stream_id}: {text[:40]}", flush=True)
                samples = wav[0].astype(np.float32)
                if len(samples) == 0:
                    continue
                sd.play(samples, samplerate=self.tts.sample_rate)
                sd.wait()
                print(f"[worker] done stream {stream.stream_id}: {text[:40]}", flush=True)
            except Exception as e:
                print(f"[worker] error (skipping stream {stream.stream_id}): {e}", flush=True)
                continue

    def start(self) -> None:
        self.start_worker()

    def stop(self) -> None:
        self.buffer.send(_STOP_SENTINEL)
        if self.worker is not None:
            self.worker.join(timeout=self.timeout)
            if self.worker.is_alive():
                # Worker still running; keep the reference so
                # start_worker() doesn't spawn a duplicate thread.
                return
            self.worker = None

    def enqueue(self, data_stream: DataStream) -> None:
        self.buffer.send(data_stream)
        self.start_worker()

    def get_stats(self) -> dict:
        return self.buffer.get_stats()


# ─── Helpers ───────────────────────────────────────────────────

def enqueue_sync(manager: TTSManager, agent_info: AgentInfo, text: str) -> None:
    manager.enqueue(DataStream(
        agent_info=agent_info,
        text_to_speech=TextToSpeech(text=text),
    ))


# ─── Test ──────────────────────────────────────────────────────

def init_tts() -> TTS:
    print("Loading model (first run downloads ~400MB)...")
    t0 = time.time()
    tts = TTS(auto_download=True)
    load_time = time.time() - t0
    print(f"Model loaded in {load_time:.1f}s")
    return tts


def test_audio(tts: TTS) -> None:
    style = tts.get_voice_style("F4")
    print("\nSample rate: ", tts.sample_rate, "\n")
    print("Synthesizing...")
    t0 = time.time()
    wav, duration = tts.synthesize(
        "딩 동.",
        voice_style=style,
        total_steps=12,
        speed=0.95,
        lang="na",
    )
    synth_time = time.time() - t0
    print(f"Synthesized {duration[0]:.2f}s of audio in {synth_time:.2f}s")
    print(f"RTF: {synth_time / duration[0]:.3f}")
    print("\nWave shape: ", wav.shape, "\n")
    sd.play(wav[0], samplerate=tts.sample_rate)
    sd.wait()


if __name__ == "__main__":
    tts = init_tts()
    test_audio(tts)
    manager = TTSManager(tts, timeout=5.0)
    enqueue_sync(manager, AgentInfo("local", "F4", 8, 1.05, "na"), "프로그램을 시작합니다. 안녕하세요.")
    enqueue_sync(manager, AgentInfo("local", "F4", 8, 1.05, "na"), "두 번째 테스트 음성입니다. 성공했나요?")
    enqueue_sync(manager, AgentInfo("local", "F4", 8, 1.05, "na"), "세 번째 테스트 음성입니다. 오늘 날씨는 어떤가요?")
    for _ in range(100):
        if manager.get_stats()["pending_count"] == 0 and (manager.worker is None or not manager.worker.is_alive()):
            break
        time.sleep(0.1)
    manager.stop()
    print("Stats:", manager.get_stats())
