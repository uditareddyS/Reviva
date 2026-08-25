"""
Test the classifier on real sessions from data/sessions.csv.

Usage:
    python tests/test_classifier.py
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


def load_sessions(csv_path: Path, n: int = TEST_SIZE) -> list[dict]:
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        return [row for i, row in enumerate(reader) if i < n]


def print_table(rows: list[dict]) -> None:
    """Print a formatted comparison table."""
    headers = ["#", "session_id", "segment", "stage", "cart", "ground_truth", "predicted", "conf", "ok?"]
    # Column widths
    widths = [2, 10, 10, 17, 8, 20, 20, 5, 3]

    def fmt_row(vals):
        parts = []
        for v, w in zip(vals, widths):
            s = str(v)
            parts.append(s.ljust(w) if len(s) <= w else s[:w - 1] + ">" if len(s) > w else s)
        return "  ".join(parts)

    print(fmt_row(headers))
    print("  ".join("-" * w for w in widths))

    correct = 0
    for i, r in enumerate(rows):
        match = r["ground_truth"] == r["predicted"]
        if match:
            correct += 1
        ok_mark = "Y" if match else "N"
        line = fmt_row([
            i + 1,
            r["session_id"],
            r["segment"],
            r["stage"],
            r["cart_value"],
            r["ground_truth"],
            r["predicted"],
            f'{r["confidence"]:.1f}',
            ok_mark,
        ])
        if not match:
            line = f"\033[91m{line}\033[0m"  # red for mismatches
        print(line)

    print()
    accuracy = correct / len(rows) * 100
    print(f"Accuracy: {correct}/{len(rows)} ({accuracy:.0f}%)")

    low_conf = [r for r in rows if r["confidence"] < 0.5]
    if low_conf:
        print(f"Low-confidence predictions (< 0.5): {len(low_conf)}")
        for r in low_conf:
            print(f"  session {r['session_id']}: {r['predicted']} (conf={r['confidence']:.2f})")


def main():
    csv_path = PROJECT_ROOT / "data" / "sessions.csv"
    if not csv_path.exists():
        print(f"Error: {csv_path} not found. Run data/generate_sessions.py first.")
        sys.exit(1)

    print(f"Loading first {TEST_SIZE} sessions from data/sessions.csv...")
    raw = load_sessions(csv_path, n=TEST_SIZE)

    print(f"Running classifier on {len(raw)} sessions (this calls the Gemini API)...\n")

    results = []
    for i, session in enumerate(raw):
        print(f"  [{i+1}/{len(raw)}] session {session['session_id']}...", end=" ", flush=True)
        pred = classify_dropoff(session)
        time.sleep(4)
        print(f"-> {pred['predicted_reason']} ({pred['confidence']:.0%})")
        results.append({
            "session_id": session["session_id"],
            "segment": session["customer_segment"],
            "stage": session["stage_reached"],
            "cart_value": session["cart_value"],
            "ground_truth": session["drop_off_reason"],
            "predicted": pred["predicted_reason"],
            "confidence": pred["confidence"],
            "reasoning": pred["reasoning"],
        })

    print()
    print_table(results)


if __name__ == "__main__":
    main()
