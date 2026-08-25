"""
Test the message generator on real sessions from data/sessions.csv.

Usage:
    python tests/test_message_generator.py
"""

TEST_SIZE = 5

import csv
import sys
import time
from pathlib import Path

# Ensure project root is on the path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent.classifier import classify_dropoff
from agent.message_generator import generate_recovery_message


def load_sessions(csv_path: Path, n: int = TEST_SIZE) -> list[dict]:
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        return [row for i, row in enumerate(reader) if i < n]


def main():
    csv_path = PROJECT_ROOT / "data" / "sessions.csv"
    if not csv_path.exists():
        print(f"Error: {csv_path} not found. Run data/generate_sessions.py first.")
        sys.exit(1)

    print(f"Loading first {TEST_SIZE} sessions from data/sessions.csv...")
    raw = load_sessions(csv_path, n=TEST_SIZE)

    print(f"Running classifier + message generator on {len(raw)} sessions...\n")

    results = []
    for i, session in enumerate(raw):
        print(f"  [{i+1}/{len(raw)}] session {session['session_id']}...", end=" ", flush=True)

        # Classify
        classification = classify_dropoff(session)
        reason = classification["predicted_reason"]
        conf = classification["confidence"]
        print(f"-> {reason} ({conf:.0%})", end=" ", flush=True)

        # Generate recovery message
        recovery = generate_recovery_message(session, classification)
        channel = recovery["channel"]
        tone = recovery["tone"]
        msg = recovery["message"]
        print(f"-> [{channel}] ({tone})")
        print(f"     \"{msg}\"")

        results.append({
            "session_id": session["session_id"],
            "reason": reason,
            "confidence": conf,
            "channel": channel,
            "tone": tone,
            "message": msg,
        })

        time.sleep(4)

    # Summary table
    print("\n" + "=" * 90)
    print(f"{'#':<3} {'session_id':<12} {'reason':<22} {'channel':<10} {'tone':<12} message")
    print("-" * 90)
    for i, r in enumerate(results):
        msg_preview = r["message"][:50] + ("..." if len(r["message"]) > 50 else "")
        print(f"{i+1:<3} {r['session_id']:<12} {r['reason']:<22} {r['channel']:<10} {r['tone']:<12} {msg_preview}")
    print("=" * 90)

    # Stats
    channels = {}
    tones = {}
    for r in results:
        channels[r["channel"]] = channels.get(r["channel"], 0) + 1
        tones[r["tone"]] = tones.get(r["tone"], 0) + 1

    print(f"\nChannels: {channels}")
    print(f"Tones: {tones}")


if __name__ == "__main__":
    main()
