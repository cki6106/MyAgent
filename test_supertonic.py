"""Minimal Supertonic TTS test."""
import time
from supertonic import TTS

print("Loading model (first run downloads ~400MB)...")
t0 = time.time()
tts = TTS()
load_time = time.time() - t0
print(f"Model loaded in {load_time:.1f}s")

style = tts.get_voice_style("M5")   # F1 명료, 8, 1.05 / F2 아나, 8, 1.05 / F3 일반, 8, 1.05 / F4 무심, 8, 1.05 / F5 저음, 8, 0.95
msg_string = "안녕하세요, 이것은 테스트입니다. 오늘 날씨가 참 좋네요. 웹사이트 주소는 https://www.example.com 입니다. 오늘 아침에 일어나서 창문을 열고 깊게 숨을 들이마신 뒤, 커피를 한 모금 마시며 창밖을 바라보니, 도심의 소음 속에서도 새들의 지저귐이 조용히 들려와서 기분이 참 좋아졌다."

msg_string = "What are the strategic implications of quantum computing on cybersecurity?"


print("Synthesizing...")
t0 = time.time()
wav, duration = tts.synthesize(
    msg_string,
    voice_style=style,  # M1~5, F1~5
    lang="ko",      # total 31,  ko,en, na
    total_steps=8,  #  5-12 
    speed=1.05,     # 0.7 ~ 2.0
)
synth_time = time.time() - t0
print(f"Synthesized {duration[0]:.2f}s of audio in {synth_time:.2f}s")
print(f"RTF: {synth_time / duration[0]:.3f}")

tts.save_audio(wav, "/home/cki6106/Proj/temp/supertonic_output.wav")
print(f"Saved to /home/cki6106/Proj/temp/supertonic_output.wav")

# Play audio
import subprocess
subprocess.run(["aplay", "-q", "/home/cki6106/Proj/temp/supertonic_output.wav"], check=False)
