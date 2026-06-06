import argparse
from pathlib import Path

from harness.loop import AgentHarness


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the demo TODO app.")
    parser.add_argument("goal", nargs="?", default="read todos")
    parser.add_argument("--host", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="llama3")
    args = parser.parse_args()

    harness = AgentHarness(
        host=args.host,
        model=args.model,
        api_key="",
        max_iterations=2,
        session_path=str(Path(".demo") / "session.jsonl"),
        no_tts=True,
    )
    try:
        print(harness.run(args.goal))
    except KeyboardInterrupt:
        print("\n[demo] Interrupted.")


if __name__ == "__main__":
    main()
