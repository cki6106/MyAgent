"""Reproduce exact user flow: ``uv run main.py --stream --tts`` then '안녕?' """
import subprocess, sys, os

if os.name == "posix":
    cmd = ["uv", "run", "main.py", "--stream", "--tts"]
else:
    cmd = [sys.executable, "main.py", "--stream", "--tts"]

p = subprocess.Popen(
    cmd,
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
out, _ = p.communicate(input="안녕?\n", timeout=30)
print(out)
