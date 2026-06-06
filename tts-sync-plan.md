# TTS-sync Plan

## Goal

Add FIFO queue buffer + worker thread-based pipeline to `tts_sync.py`. Main thread sends `DataStream` to queue. A worker thread drains the queue, synthesizes, and plays audio in memory.


## Data Model

`AgentInfo`, `TextToSpeech`, `DataStream` are simple dataclasses and should stay that way.

---

## Component 1: QueueBuffer

Thread-safe FIFO with `threading.Condition` on top of `collections.deque`. No flush/resume protocol; `flush_queue_buffer()` is a no-op in the current implementation. Stats tracking is best-effort without extra locking.

### Fields

```python
from collections import deque
from dataclasses import dataclass

class QueueBuffer:
    _lock: threading.Lock
    _not_empty: threading.Condition
    _queue: deque[DataStream]
    _stream_id_counter: int
    _stream_counter: int
    current_stream_count: int
    max_stream_count: int
    max_tts_size: int
    total_tts_size: int
    max_total_tts_size: int
    total_streams: int
```

### Methods

#### `send(data_stream) -> None`

1. Acquire `_not_empty`.
2. If not `_STOP_SENTINEL`:
   - Increment `current_stream_count`.
   - Update `max_stream_count`.
   - Read `tts_len` from text.
   - Update `max_tts_size`, `total_tts_size`.
   - Assign `stream_id` from `_stream_id_counter` and increment it.
   - Increment `total_streams`.
3. Append to `_queue`.
4. Notify waiters.

#### `receive() -> object`

1. Acquire `_not_empty`.
2. While empty: wait.
3. Pop front.
4. If popped item is `_STOP_SENTINEL`: return sentinel **without touching counters**.
5. Decrement `current_stream_count`.
6. If count hits 0, snapshot `max_total_tts_size` and reset `total_tts_size`.
7. Return `DataStream`.

#### `flush_queue_buffer() -> None`

Current implementation: no-op. It remains only as an API compatibility shim.

#### `get_stats() -> dict`

```python
def get_stats(self) -> dict:
    return {
        "current_stream_count": self.current_stream_count,
        "max_stream_count": self.max_stream_count,
        "total_streams": self.total_streams,
        "max_tts_size": self.max_tts_size,
        "total_tts_size": self.total_tts_size,
        "max_total_tts_size": self.max_total_tts_size,
        "pending_count": len(self._queue),
    }
```

---

## Component 2: Audio playback (in-memory, no files)

Use `sounddevice` directly with numpy arrays. Keep it blocking in the worker thread.

```python
def _play_samples(samples: np.ndarray, samplerate: int) -> None:
    sd.play(samples, samplerate=samplerate)
    sd.wait()
```

No temp files, no subprocess players.

---

## Component 3: Worker thread

Pure sync worker loop. Synthesize and play are blocking by design and acceptable here.

```python
class TTSManager:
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

    def _tts_worker_loop(self) -> None:
        while True:
            item = self.buffer.receive()
            if item is _STOP_SENTINEL:
                break
            stream: DataStream = item
            ...
```

Note: worker thread is **not** daemon so `join()` can stop it cleanly.

---

## Component 4: TTSManager lifecycle

### `start()`

```python
def start(self) -> None:
    self.start_worker()
```

### `stop()`

```python
def stop(self) -> None:
    self.buffer.send(_STOP_SENTINEL)
    if self.worker is not None:
        self.worker.join(timeout=self.timeout)
        self.worker = None
```

`_STOP_SENTINEL` is sent through the same queue. The worker pops it and breaks the loop.

### `enqueue()`

```python
def enqueue(self, data_stream: DataStream) -> None:
    self.buffer.send(data_stream)
    self.start_worker()
```

### `enqueue_sync()`

```python
def enqueue_sync(self, data_stream: DataStream) -> None:
    self.buffer.send(data_stream)
    self.start_worker()
```

Both paths are identical after cleanup; they share the sync worker. The distinction is retained only for API clarity.

### `get_stats()`

```python
def get_stats(self) -> dict:
    return self.buffer.get_stats()
```

---

## Component 5: Compatibility helpers

### Module-level `enqueue_sync`

```python
def enqueue_sync(manager, agent_info, text):
    manager.enqueue_sync(DataStream(
        agent_info=agent_info,
        text_to_speech=TextToSpeech(text=text),
    ))
```

---

## File Changes

- `tts_sync.py` — all changes inline. No new files.
- `tts-sync-plan.md` — this file.

## Dependencies

- `threading` — worker thread + locks + condition variable
- `collections.deque` — FIFO queue
- `dataclasses` — data models
- `re` — sentence splitter
- `sounddevice` — in-memory playback
- No new pip packages required

