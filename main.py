import os
import sys
import time as _time
import argparse
import datetime

from pathlib import Path

from harness.loop import AgentHarness, strip_emoji

from tts import init_tts, test_audio, TTSManager, enqueue_sync, AgentInfo


def mains() -> None:
    parser = argparse.ArgumentParser(description="Agent Harness")
    parser.add_argument("--host", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="gemma-4-e4b")
    parser.add_argument("--max-iterations", type=int, default=50)
    parser.add_argument("--session", default="agent_session.jsonl")
    parser.add_argument("--tts", action="store_true")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--voice", default="F4")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    api_key = __import__("os").environ.get("LLM_API_KEY", "")

    harness = AgentHarness(
        host=args.host,
        model=args.model,
        api_key=api_key,
        max_iterations=args.max_iterations,
        session_path=args.session,
        no_tts=not args.tts,
        stream=args.stream,
        timeout=args.timeout,
    )
    
    tts = init_tts()
    if harness.no_tts != True:
        test_audio(tts)
    
    manager = TTSManager(tts, timeout=5.0)
    _tts_enqueue = lambda text, _manager=manager: enqueue_sync(
        _manager, AgentInfo("local", "F4", 8, 1.05, "ko"), text
    )
    harness.on_tts_token = _tts_enqueue
    
    print("Ready. Type /exit to quit.")
    try:
        while True:
            try:
                goal = input("Goal> ").strip()
                s_time = _time.time()
                dt = datetime.datetime.fromtimestamp(s_time)
                #print("\n[Main] goal start :", dt.strftime("%Y:%m:%d-%H:%M:%S.") + f"{int(dt.microsecond/1000):03d}" )
                
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not goal:
                continue
            if goal.lower() == "/exit":
                break
            try:
                result = harness.run(goal)
                if result:
                    if harness.stream != True:
                        print(result)
                        
                        if not harness.no_tts:
                            enqueue_sync(manager, AgentInfo("local", "F4", 8, 1.05, "ko"), strip_emoji(result))
                        
            except KeyboardInterrupt:
                print("\n[Harness] Interrupted.")
            except Exception as exc:
                print(f"[Harness] Error: {exc}")
    finally:
        harness.close()


if __name__ == "__main__":
    mains()
