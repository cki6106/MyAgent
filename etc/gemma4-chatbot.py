#!/usr/bin/env python3
"""
Gemma 4 Multi-Modal Chatbot
Interactive CLI chatbot that uses Gemma 4 via llama-server for text,
vision (images), and audio (transcription) in a single conversation.

Modes:
  --chat          Interactive chat (default)
  --one-shot      Single prompt + optional media, then exit
  --demo          Run through a demo sequence with built-in assets

Inputs:
  Text: type normally, press Enter
  Image: type "image <path>" or drag-drop
  Audio: type "audio <path>" to transcribe and attach
  Mic: type "mic" to record from microphone (5s)

Commands:
  /help       Show help
  /history    Show conversation history
  /clear      Clear conversation history
  /status     Show server & capability status
  /quit       Exit (or Ctrl+D)

Usage:
  python gemma-chatbot.py                           # Interactive chat
  python gemma-chatbot.py --one-shot "What's this?" --image photo.jpg
  python gemma-chatbot.py --demo
  python gemma-chatbot.py --host localhost:8080
"""

import argparse
import base64
import io
import json
import os
import sys
import time
import wave as wave_mod
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import httpx
except ImportError:
    print("ERROR: httpx required. Install: pip install httpx")
    sys.exit(1)

try:
    from PIL import Image
except ImportError:
    print("ERROR: Pillow required. Install: pip install Pillow")
    sys.exit(1)

DEFAULT_HOST = "http://127.0.0.1:8080"
API_KEY = os.environ.get("LLM_API_KEY", "sk-231049198c08781eedab21124a33db77a50c1f47140da5a5b1f72d878495fb97")
API_MODEL = "Qwen-3.6-35B-A3B-Q4_K_M"

# ── HTTP helpers ──────────────────────────────────────────────────────────────


def _base_url(host: str) -> str:
    return host.rstrip("/")


def _headers() -> dict:
    return {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }


# ── Server health check ──────────────────────────────────────────────────────


def check_server(host: str) -> dict:
    """Check if llama-server is healthy."""
    url = f"{_base_url(host)}/health"
    start = time.time()
    try:
        resp = httpx.get(url, timeout=5.0)
        elapsed = time.time() - start
        if resp.status_code == 200:
            return {"ok": True, "time_ms": round(elapsed * 1000), "detail": resp.text}
        return {"ok": False, "time_ms": round(elapsed * 1000), "detail": f"HTTP {resp.status_code}"}
    except httpx.ConnectError:
        elapsed = time.time() - start
        return {"ok": False, "time_ms": round(elapsed * 1000), "detail": "Connection refused"}
    except Exception as e:
        elapsed = time.time() - start
        return {"ok": False, "time_ms": round(elapsed * 1000), "detail": str(e)}


# ── LLM client ────────────────────────────────────────────────────────────────


def _build_extended_usage(usage: dict, timings: Optional[dict] = None,
                          elapsed: float = 0.0) -> dict:
    """Build an extended usage dict with timing info.

    If real timings are provided (from stream mode [DONE] event), use them.
    Otherwise, compute rough estimates from wall-clock elapsed time.
    """
    extended = {k: int(v) if isinstance(v, (int, float)) else v for k, v in usage.items()}
    if timings:
        extended["prompt_ms"] = timings.get("prompt_ms")
        extended["predicted_ms"] = timings.get("predicted_ms")
        extended["total_ms"] = timings.get("total_ms")
        extended["prompt_per_second"] = timings.get("prompt_per_second")
        extended["predicted_per_second"] = timings.get("predicted_per_second")
    else:
        # No real timings — rough estimates
        extended["prompt_ms"] = round(elapsed * 500)
        extended["predicted_ms"] = round(elapsed * 500)
        extended["total_ms"] = round(elapsed * 1000)
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        if prompt and isinstance(prompt, (int, float)) and prompt > 0:
            extended["prompt_per_second"] = round(prompt / (elapsed * 0.5), 1)
        if completion and isinstance(completion, (int, float)) and completion > 0:
            extended["predicted_per_second"] = round(completion / (elapsed * 0.5), 1)
    return extended


def chat_with_multimodal(
    host: str,
    messages: List[dict],
    temperature: float = 0.1,
    max_tokens: int = 2048,
    timeout: float = 300.0,
    stream: bool = False,
) -> Tuple[str, Dict[str, int]]:
    """Send a multimodal chat request to the LLM API.

    Each message can contain text, images, and/or audio.

    If stream=True, consume the server stream and print tokens as they arrive.
    """
    url = f"{_base_url(host)}/v1/chat/completions"
    payload = {
        "model": API_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    headers = _headers()

    start = time.time()
    try:
        if stream:
            return _chat_stream(url, payload, headers, start)
        return _chat_nonstream(url, payload, headers, start)
    except httpx.TimeoutException:
        elapsed = time.time() - start
        print(f"\n[LLM] Timeout after {elapsed:.1f}s")
        return "[Timeout]", {}
    except Exception as e:
        print(f"\n[LLM] Error: {type(e).__name__}: {e}")
        return f"[Error: {e}]", {}


def _chat_stream(url: str, payload: dict, headers: dict, start: float) -> Tuple[str, Dict[str, int]]:
    """Stream mode: consume SSE events and assemble response."""
    with httpx.Client(timeout=300.0) as client:
        with client.stream("POST", url, json=payload, headers=headers) as resp:
            resp.raise_for_status()
            text_parts = []
            usage = {}
            timings = None
            prompt_tokens = None
            generated_tokens = None

            for line in resp.iter_lines():
                if not line:
                    continue
                if isinstance(line, bytes):
                    line = line.decode("utf-8", errors="replace")
                line = line.strip()

                # End of stream — parse [DONE] event for final usage/timings
                if line == "data: [DONE]" or line == "[DONE]":
                    done_data = line[len("data: "):].strip() if line.startswith("data: ") else line
                    if done_data and done_data != "[DONE]":
                        try:
                            done_event = json.loads(done_data)
                            if done_event.get("usage"):
                                usage = done_event["usage"]
                            if done_event.get("timings"):
                                timings = done_event["timings"]
                                prompt_tokens = timings.get("prompt_n")
                                generated_tokens = timings.get("predicted_n")
                        except json.JSONDecodeError:
                            pass
                    break

                if line.startswith("data: "):
                    line = line[len("data: "):]
                if not line or line == "[DONE]":
                    continue

                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue

                # Capture usage/timings from intermediate events (fallback)
                if event.get("usage"):
                    usage = event["usage"]
                if event.get("timings"):
                    timings = event["timings"]
                    if prompt_tokens is None:
                        prompt_tokens = timings.get("prompt_n")
                    if generated_tokens is None:
                        generated_tokens = timings.get("predicted_n")

                choices = event.get("choices", [])
                if not choices:
                    continue

                delta = choices[0].get("delta", {})
                token = delta.get("content")
                if token:
                    print(token, end="", flush=True)
                    text_parts.append(token)

            elapsed = time.time() - start

            if usage:
                total = usage.get("total_tokens", "?")
                prompt = usage.get("prompt_tokens", "?")
                completion = usage.get("completion_tokens", "?")
                print(f"\n[LLM] Response stream completed in {elapsed:.1f}s "
                      f"(total={total}, prompt={prompt}, generated={completion})")
                usage = _build_extended_usage(usage, timings, elapsed)
            elif prompt_tokens is not None or generated_tokens is not None:
                total = (prompt_tokens or 0) + (generated_tokens or 0)
                print(f"\n[LLM] Response stream completed in {elapsed:.1f}s "
                      f"(total={total}, prompt={prompt_tokens}, generated={generated_tokens})")
                base = {
                    "total_tokens": total,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": generated_tokens,
                }
                usage = _build_extended_usage(base, timings, elapsed)
            else:
                print(f"\n[LLM] Response stream completed in {elapsed:.1f}s")

            return "".join(text_parts), usage


def _chat_nonstream(url: str, payload: dict, headers: dict, start: float) -> Tuple[str, Dict[str, int]]:
    """Non-stream mode: single request, parse JSON response."""
    with httpx.Client(timeout=300.0) as client:
        resp = client.post(url, json=payload, headers=headers)
        elapsed = time.time() - start

        if resp.status_code == 200:
            data = resp.json()
            choices = data.get("choices")
            if not choices:
                print(f"\n[LLM] Empty response from server")
                return "[Error: empty response]", {}
            message = choices[0].get("message", {})
            if not message:
                print(f"\n[LLM] Missing 'message' in response")
                return "[Error: missing message]", {}
            text = message.get("content", "")
            usage = data.get("usage", {})
            extended = _build_extended_usage(usage, None, elapsed)

            total = usage.get("total_tokens", "?")
            prompt = usage.get("prompt_tokens", "?")
            completion = usage.get("completion_tokens", "?")
            parts = [f"\n[LLM] Response in {elapsed:.1f}s"]
            if total:
                parts.append(f"(total={total}, prompt={prompt}, generated={completion})")
            print(" ".join(parts))
            return text, extended
        else:
            print(f"\n[LLM] HTTP {resp.status_code} ({elapsed:.1f}s)")
            print(f"  {resp.text[:300]}")
            return f"[Error HTTP {resp.status_code}]", {}


# ── Message builder ───────────────────────────────────────────────────────────


def build_message(role: str, text: str = "",
                  images: Optional[List[bytes]] = None,
                  audio: Optional[bytes] = None,
                  audio_format: str = "wav") -> dict:
    """Build an OpenAI-style chat completion message dict for multimodal content.

    Audio uses the /v1/chat/completions schema:
    {"type": "input_audio", "input_audio": {"data": "<base64>", "format": "<wav|mp3|...>"}}
    """
    if audio:
        b64_audio = base64.b64encode(audio).decode()
        content = [
            {"type": "text", "text": text},
            {"type": "input_audio", "input_audio": {"data": b64_audio, "format": audio_format}},
        ]
    elif images:
        content = [{"type": "text", "text": text}]
        for img_bytes in images:
            b64 = base64.b64encode(img_bytes).decode()
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })
    else:
        content = text

    return {"role": role, "content": content}


# ── Audio helpers ─────────────────────────────────────────────────────────────

_AUDIO_TARGET_SR = 16000
_AUDIO_TARGET_CHANNELS = 1


def _convert_audio_to_target(path: Path) -> Optional[bytes]:
    """Convert an audio file to 16kHz mono WAV bytes.

    llama-server's audio transcription expects 16kHz mono PCM.
    Uses pydub for universal format conversion (WAV/FLAC/OGG/MP3).
    """
    try:
        from pydub import AudioSegment
        audio = AudioSegment.from_file(str(path))
        audio = audio.set_channels(_AUDIO_TARGET_CHANNELS).set_frame_rate(_AUDIO_TARGET_SR)
        buf = io.BytesIO()
        audio.export(buf, format="wav")
        return buf.getvalue()
    except ImportError:
        print("  pydub not installed. Install: pip install pydub")
        print("  Falling back to raw file read (sample rate may not match 16kHz).")
        return path.read_bytes()
    except Exception as e:
        print(f"  Audio conversion error: {e}")
        print("  Falling back to raw file read.")
        return path.read_bytes()


def read_audio_file(path: str) -> Optional[bytes]:
    """Read an audio file and convert to 16kHz mono WAV bytes.

    Supported formats: .wav, .flac, .ogg, .mp3
    All formats are converted via pydub to 16kHz mono WAV
    to match llama-server's audio transcription requirements.
    """
    p = Path(path)
    if not p.exists():
        print(f"  Audio file not found: {path}")
        return None
    return _convert_audio_to_target(p)


def record_mic(duration_sec: float = 5.0) -> Optional[bytes]:
    """Record audio from microphone and return WAV bytes."""
    try:
        import sounddevice as sd
    except ImportError:
        print("  ERROR: sounddevice not installed for mic recording")
        return None

    sr = _AUDIO_TARGET_SR
    samples = int(sr * duration_sec)
    print(f"  Recording {duration_sec}s from microphone... speak now.")
    audio = sd.rec(samples, samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    print("  Done.")

    # Normalize
    peak = np.max(np.abs(audio))
    if peak > 0.001:
        audio = audio / peak * 0.85
    else:
        print("  Warning: very low audio level — transcription may fail.")

    buf = io.BytesIO()
    with wave_mod.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((audio * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


# ── Image helpers ─────────────────────────────────────────────────────────────

_IMAGE_MAX_DIM = 768


def read_image_file(path: str) -> Optional[bytes]:
    """Read an image file and return JPEG bytes, resized to max_dim."""
    p = Path(path)
    if not p.exists():
        print(f"  Image file not found: {path}")
        return None

    try:
        img = Image.open(p)
        if max(img.size) > _IMAGE_MAX_DIM:
            ratio = _IMAGE_MAX_DIM / max(img.size)
            new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
        if img.mode != "RGB":
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()
    except Exception as e:
        print(f"  Image read error: {e}")
        return None


def read_multiple_images(paths: List[str]) -> List[bytes]:
    """Read multiple image files, return list of JPEG bytes."""
    images = []
    for p in paths:
        img_bytes = read_image_file(p)
        if img_bytes:
            images.append(img_bytes)
    return images


# ── Chatbot engine ────────────────────────────────────────────────────────────


class GemmaChatbot:
    def __init__(self, host: str, temperature: float = 0.1, max_tokens: int = 2048):
        self.host = host
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.history: List[dict] = []
        self.system_prompt: Optional[str] = None
        self.total_requests = 0
        self.total_latency_ms = 0.0
        self.last_usage: Dict[str, int] = {}

    def set_system(self, prompt: str):
        """Set the system prompt for the conversation."""
        self.system_prompt = prompt

    def add_user_message(self, text: str, images: Optional[List[bytes]] = None,
                         audio: Optional[bytes] = None, audio_format: str = "wav"):
        """Add a user message (with optional images/audio) to the conversation."""
        msg = build_message("user", text, images, audio, audio_format)
        self.history.append(msg)

    def get_response(self, stream: bool = False) -> str:
        """Send the conversation history and get an assistant response."""
        messages = (
            [{"role": "system", "content": self.system_prompt}] + self.history
            if self.system_prompt
            else self.history[:]
        )

        if not messages:
            return "[Error: no messages to send]"

        self.total_requests += 1
        start = time.time()
        response, usage = chat_with_multimodal(
            self.host, messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=stream,
        )
        elapsed = time.time() - start
        self.total_latency_ms += elapsed * 1000

        if response and not response.startswith("[Error") and not response.startswith("[Timeout"):
            self.history.append({"role": "assistant", "content": response})

        self.last_usage = usage
        return response

    def clear_history(self):
        """Clear the conversation history."""
        self.history.clear()

    def get_history(self) -> List[dict]:
        """Return the conversation history."""
        return self.history[:]

    def get_stats(self) -> dict:
        """Return usage statistics."""
        return {
            "total_requests": self.total_requests,
            "avg_latency_ms": round(self.total_latency_ms / max(self.total_requests, 1)),
            "history_size": len(self.history),
        }


# ── One-shot mode ─────────────────────────────────────────────────────────────


def run_one_shot(host: str, prompt: str, image_files: Optional[List[str]] = None,
                 audio_file: Optional[str] = None, temperature: float = 0.1,
                 max_tokens: int = 2048):
    """Run a single prompt with optional media, print response, exit."""
    bot = GemmaChatbot(host, temperature, max_tokens)

    images = read_multiple_images(image_files) if image_files else None
    audio = read_audio_file(audio_file) if audio_file else None

    bot.add_user_message(prompt, images, audio)
    response = bot.get_response()

    print(f"\n{'='*60}")
    print("RESPONSE:")
    print(f"{'='*60}")
    print(response)
    print()


# ── Demo mode ─────────────────────────────────────────────────────────────────


def run_demo(host: str):
    """Run a demo sequence showing text, vision, and audio capabilities."""
    bot = GemmaChatbot(host)
    bot.set_system("You are a helpful AI assistant. Be concise and friendly.")

    print("=" * 60)
    print("GEMMA 4 MULTI-MODAL CHATBOT — DEMO")
    print("=" * 60)

    # 1. Text-only
    print("\n--- 1. Text-only prompt ---")
    bot.add_user_message("What can you do? List your capabilities.")
    print("User: What can you do?")
    response = bot.get_response()
    print(f"AI:  {response[:200]}")

    # 2. Vision
    print("\n--- 2. Vision prompt ---")
    try:
        img = Image.new("RGB", (200, 100), color="white")
        from PIL import ImageDraw, ImageFont
        draw = ImageDraw.Draw(img)
        draw.rectangle([10, 10, 100, 50], fill="red")
        draw.rectangle([110, 10, 190, 50], fill="blue")
        draw.text((50, 60), "Hello!", fill="black")

        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        img_bytes = buf.getvalue()

        bot.add_user_message("What shapes do you see in this image?", images=[img_bytes])
        print("User: [Image] What shapes do you see?")
        response = bot.get_response()
        print(f"AI:  {response[:200]}")
    except Exception as e:
        print(f"  Vision demo skipped: {e}")

    # 3. Audio transcription
    print("\n--- 3. Audio transcription ---")
    sr = _AUDIO_TARGET_SR
    duration = 3.0
    t = np.linspace(0, duration, int(sr * duration), False)
    audio_wave = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    buf = io.BytesIO()
    with wave_mod.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((audio_wave * 32767).astype(np.int16).tobytes())
    audio_bytes = buf.getvalue()

    bot.add_user_message("What do you hear in this audio? (hint: it's a single tone)", audio=audio_bytes)
    print("User: [Audio 3s] What do you hear? (hint: single tone)")
    response = bot.get_response()
    print(f"AI:  {response[:200]}")

    # 4. Multi-image
    print("\n--- 4. Multi-image comparison ---")
    try:
        img1 = Image.new("RGB", (200, 100), color="red")
        img2 = Image.new("RGB", (200, 100), color="blue")
        buf1 = io.BytesIO()
        buf2 = io.BytesIO()
        img1.save(buf1, format="JPEG")
        img2.save(buf2, format="JPEG")

        bot.add_user_message("Compare these two images.",
                             images=[buf1.getvalue(), buf2.getvalue()])
        print("User: [2 Images] Compare these.")
        response = bot.get_response()
        print(f"AI:  {response[:200]}")
    except Exception as e:
        print(f"  Multi-image demo skipped: {e}")

    # Summary
    stats = bot.get_stats()
    print(f"\n{'='*60}")
    print(f"DEMO COMPLETE: {stats['total_requests']} requests, "
          f"avg {stats['avg_latency_ms']}ms latency")
    print(f"{'='*60}")


# ── Interactive mode ──────────────────────────────────────────────────────────


class InteractiveChatbot(GemmaChatbot):
    """Interactive CLI chatbot with multimodal input support."""

    PROMPT = "\x1b[32m>>>\x1b[0m "  # Green >>>
    AI_PROMPT = "\x1b[33mAI\x1b[0m: "  # Yellow AI:

    def __init__(self, host: str, temperature: float = 0.1, max_tokens: int = 2048):
        super().__init__(host, temperature, max_tokens)
        self.running = True

    def show_help(self):
        print("""
Commands:
  /help         Show this help
  /history      Show conversation history
  /clear        Clear conversation history
  /status       Show server & capability status
  /quit         Exit the chatbot
  /set-temp N   Set temperature (0.0-1.0)
  /set-tokens N Set max_tokens

Multimodal input:
  image <path>  Attach image(s) to NEXT message
  audio <path>  Transcribe and attach audio to NEXT message
  mic           Record from microphone and attach to NEXT message
  Note: image/audio/mic can be on a separate line from your text.

Tips:
  - Images are sent to the LLM for visual analysis
  - Audio is transcribed and the transcript is attached
  - You can attach multiple images: image file1.jpg file2.jpg
  - Use Ctrl+D or /quit to exit
""")

    def show_status(self):
        stats = self.get_stats()
        server = check_server(self.host)
        print(f"\n{'='*60}")
        print("STATUS")
        print(f"{'='*60}")
        print(f"  Server: {'OK' if server['ok'] else 'DOWN'} "
              f"({server.get('time_ms', '?')}ms)")
        if not server['ok']:
            print(f"  Detail: {server.get('detail', '')}")
        print(f"  Requests: {stats['total_requests']}")
        print(f"  Avg latency: {stats['avg_latency_ms']}ms")
        print(f"  History size: {stats['history_size']} messages")
        print(f"  Temperature: {self.temperature}")
        print(f"  Max tokens: {self.max_tokens}")
        print(f"{'='*60}")

    def show_history(self):
        print(f"\n{'='*60}")
        print(f"CONVERSATION HISTORY ({len(self.history)} messages)")
        print(f"{'='*60}")
        for i, msg in enumerate(self.history):
            role = msg["role"].upper()
            content = msg.get("content", "")
            if isinstance(content, list):
                text_parts = []
                for part in content:
                    if part.get("type") == "text":
                        text_parts.append(part.get("text", ""))
                    elif part.get("type") == "image_url":
                        text_parts.append("[IMAGE]")
                    elif part.get("type") == "input_audio":
                        text_parts.append("[AUDIO]")
                text = "\n".join(text_parts)
            else:
                text = content
            text_str = str(text)
            print(f"  [{i+1}] {role}: {text_str[:100]}{'...' if len(text_str) > 100 else ''}")
        print(f"{'='*60}")

    def parse_input(self, raw: str) -> Tuple[str, Optional[List[bytes]], Optional[bytes], str]:
        """
        Parse user input. Returns (text, images, audio, audio_format).
        Handles:
          - "image file1.jpg file2.jpg" -> attach images
          - "audio file.wav" -> transcribe and attach
          - "mic" -> record from mic
          - "/command" -> internal commands
          - plain text -> normal message
        """
        text = raw.strip()
        images: List[bytes] = []
        audio: Optional[bytes] = None
        audio_format = "wav"

        if not text:
            return text, images, audio, audio_format

        if text.startswith("image "):
            paths = text[6:].strip().split()
            images = read_multiple_images(paths)
            return f"[Attached {len(images)} image(s)]", images, audio, audio_format

        if text.startswith("audio "):
            path = text[6:].strip()
            audio_bytes = read_audio_file(path)
            if audio_bytes:
                audio = audio_bytes
                return f"[Transcribed audio: {path}]", None, audio, audio_format
            return text, images, audio, audio_format

        if text == "mic":
            wav_bytes = record_mic(5.0)
            if wav_bytes:
                audio = wav_bytes
                return "[Recorded 5s from microphone]", None, audio, audio_format
            return text, images, audio, audio_format

        return text, images, audio, audio_format

    def _format_usage(self, usage: Dict[str, int]) -> str:
        """Format usage/timing data in llama.cpp style."""
        prompt_ms = usage.get("prompt_ms")
        predicted_ms = usage.get("predicted_ms")
        total_ms = usage.get("total_ms")
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        prompt_tok_s = usage.get("prompt_per_second")
        predicted_tok_s = usage.get("predicted_per_second")

        parts = []
        if prompt_ms is not None and prompt is not None and prompt > 0:
            d_prompt = prompt_ms / prompt
            parts.append(f"\nPrompt eval time = {prompt_ms:10.2f} ms / {prompt:5d} tokens ( {d_prompt:6.2f} ms/t, {prompt_tok_s or 0:8.2f} t/s )")
        if predicted_ms is not None and completion is not None and completion > 0:
            d_completion = predicted_ms / completion
            parts.append(f"       eval time = {predicted_ms:10.2f} ms / {completion:5d} tokens ( {d_completion:6.2f} ms/t, {predicted_tok_s or 0:8.2f} t/s )")
        if total_ms is not None:
            parts.append(f"      total time = {total_ms:10.2f} ms")
        return "".join(parts)

    def run(self):
        """Run the interactive chat loop."""
        print("=" * 60)
        print("GEMMA 4 MULTI-MODAL CHATBOT")
        print("=" * 60)
        print(f"Server: {self.host}")

        server = check_server(self.host)
        if server['ok']:
            print(f"Server OK ({server['time_ms']}ms)")
        else:
            print(f"Server: {server['detail']}")
            print("(Continuing anyway — errors will be reported per-request)")

        print("\nType /help for commands, image/audio/mic for media.")
        print("Images: 'image file.jpg' | Audio: 'audio file.wav' | Mic: 'mic'")
        print()

        pending_images: Optional[List[bytes]] = None
        pending_audio: Optional[bytes] = None

        try:
            while self.running:
                try:
                    raw = input(self.PROMPT)
                except (EOFError, KeyboardInterrupt):
                    print("\nExiting...")
                    break

                # Parse input
                text, images, audio, audio_fmt = self.parse_input(raw)
                pending_images = images if images else pending_images
                pending_audio = audio if audio else pending_audio

                # Check for /commands
                if text.startswith("/"):
                    parts = text.split(maxsplit=1)
                    cmd = parts[0].lower()
                    arg = parts[1] if len(parts) > 1 else ""

                    if cmd == "/help":
                        self.show_help()
                    elif cmd == "/history":
                        self.show_history()
                    elif cmd == "/clear":
                        self.clear_history()
                        pending_images = None
                        pending_audio = None
                        print("History cleared.")
                    elif cmd == "/status":
                        self.show_status()
                    elif cmd == "/quit" or cmd == "/exit":
                        self.running = False
                    elif cmd == "/set-temp":
                        try:
                            self.temperature = float(arg)
                            print(f"Temperature set to {self.temperature}")
                        except ValueError:
                            print("Invalid temperature. Use 0.0-1.0")
                    elif cmd == "/set-tokens":
                        try:
                            self.max_tokens = int(arg)
                            print(f"Max tokens set to {self.max_tokens}")
                        except ValueError:
                            print("Invalid max_tokens")
                    elif cmd == "/sys":
                        if arg:
                            self.set_system(arg)
                            print("System prompt set.")
                        else:
                            print(f"Current system: {self.system_prompt or '(none)'}")
                    else:
                        print(f"Unknown command: {cmd}. Type /help for options.")

                    # Reset pending media after command
                    if cmd in ("/clear", "/help", "/status", "/history", "/quit",
                               "/exit", "/set-temp", "/set-tokens", "/sys"):
                        pending_images = None
                        pending_audio = None
                    continue

                # If no text and just media, skip
                if not text and not pending_images and not pending_audio:
                    continue

                # Build and send message
                all_images = (pending_images or []) + (images or [])
                all_audio = pending_audio or audio

                self.add_user_message(text, all_images or None, all_audio, audio_fmt)

                display_text = text
                if all_images:
                    display_text = f"[{len(all_images)} image(s)] " + text
                if all_audio:
                    display_text = f"[audio] " + text
                print(f"\n{self.AI_PROMPT}", end="", flush=True)

                response = self.get_response(stream=True)

                if response.startswith("[Error") or response.startswith("[Timeout"):
                    print(response)
                else:
                    usage = getattr(self, "last_usage", {})
                    if usage:
                        print(self._format_usage(usage))
                    else:
                        print("\n[LLM] Usage: unavailable")

                # Reset pending media
                pending_images = None
                pending_audio = None

        except KeyboardInterrupt:
            print("\nExiting...")

        # Final stats
        stats = self.get_stats()
        print(f"\nSession: {stats['total_requests']} requests, "
              f"avg {stats['avg_latency_ms']}ms")


# ── Main ──────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Gemma 4 Multi-Modal Chatbot")
    parser.add_argument("--host", default=DEFAULT_HOST,
                        help=f"LLM server host (default: {DEFAULT_HOST})")
    parser.add_argument("--mode", choices=["chat", "one-shot", "demo"],
                        default="chat", help="Mode (default: chat)")
    parser.add_argument("--prompt", "-p", default="Hello, what can you do?",
                        help="Prompt for one-shot mode")
    parser.add_argument("--image", "-i", action="append", default=None,
                        help="Image file(s) to attach (one-shot mode)")
    parser.add_argument("--audio", "-a", default=None,
                        help="Audio file to transcribe and attach (one-shot mode)")
    parser.add_argument("--temperature", "-t", type=float, default=0.1,
                        help="Sampling temperature (default: 0.1)")
    parser.add_argument("--max-tokens", "-m", type=int, default=2048,
                        help="Max response tokens (default: 2048)")
    parser.add_argument("--system", "-s", default=None,
                        help="System prompt")
    args = parser.parse_args()

    if args.mode == "demo":
        run_demo(args.host)
    elif args.mode == "one-shot":
        run_one_shot(args.host, args.prompt, args.image, args.audio,
                     args.temperature, args.max_tokens)
    else:
        bot = InteractiveChatbot(args.host, args.temperature, args.max_tokens)
        if args.system:
            bot.set_system(args.system)
        bot.run()


if __name__ == "__main__":
    main()
