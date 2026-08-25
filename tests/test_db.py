"""
End-to-end pipeline test: sessions -> classify -> stopping rules -> messages -> outcomes -> DB.

Processes the first 8 sessions through the full pipeline and saves
everything to storage/recovery_agent.db. Prints summary stats at the end.

Usage:
    py tests/test_db.py
"""

TEST_SIZE = 8

import csv
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Remove any existing test DB so we start fresh
DB_PATH = PROJECT_ROOT / "storage" / "recovery_agent.db"
if DB_PATH.exists():
    os.remove(DB_PATH)

from agent.classifier import classify_dropoff
from agent.message_generator import generate_recovery_message
from agent.outcome_simulator import simulate_outcome
from agent.stopping_rules import can_send_recovery
from storage.db import (
    init_db,
    save_session_classification,
    get_attempt_history,
    save_recovery_attempt,
    get_summary_stats,
)


def load_sessions(csv_path: Path, n: int = TEST_SIZE) -> list[dict]:
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        return [row for i, row in enumerate(reader) if i < n]


def main():
    csv_path = PROJECT_ROOT / "data" / "sessions.csv"
    if not csv_path.exists():
        print(f"Error: {csv_path} not found. Run data/generate_sessions.py first.")
        sys.exit(1)

    # Initialize DB
    init_db()
    print(f"Database initialized at {DB_PATH}\n")

    # Load sessions
    print(f"Loading first {TEST_SIZE} sessions from data/sessions.csv...")
    raw = load_sessions(csv_path, n=TEST_SIZE)
    print(f"Processing {len(raw)} sessions through full pipeline...\n")

    for i, session in enumerate(raw):
        session_id = session["session_id"]
        print(f"  [{i+1}/{len(raw)}] session {session_id}...", end=" ", flush=True)

        # Step 1: Classify
        classification = classify_dropoff(session)
        reason = classification["predicted_reason"]
        conf = classification["confidence"]
        print(f"classify={reason} ({conf:.0%})", end=" ", flush=True)

        # Save classification
        save_session_classification(session, classification)

        # Step 2: Check stopping rules
        history = get_attempt_history(session_id)
        rule_check = can_send_recovery(session_id, history)
        allowed = rule_check["allowed"]
        rule_reason = rule_check["reason"]
        print(f"rule={'OK' if allowed else 'BLOCKED'}", end=" ", flush=True)

        if allowed:
            # Step 3: Generate message
            time.sleep(4)
            msg = generate_recovery_message(session, classification)
            channel = msg["channel"]
            print(f"msg=[{channel}]", end=" ", flush=True)

            # Step 4: Simulate outcome
            outcome = simulate_outcome(session, classification, msg, seed=i)
            print(f"outcome={outcome}", end=" ", flush=True)

            # Step 5: Save attempt
            save_recovery_attempt(
                session_id=session_id,
                channel=channel,
                message=msg["message"],
                tone=msg["tone"],
                stopping_rule_reason=rule_reason,
                outcome=outcome,
            )
        else:
            channel = "N/A"
            outcome = "N/A"
            print(f"msg=skipped outcome=skipped", end=" ", flush=True)

        print()

    # Print summary stats
    print(f"\n{'=' * 60}")
    print("DATABASE SUMMARY STATS")
    print("=" * 60)
    stats = get_summary_stats()
    print(f"  Total sessions processed: {stats['total_sessions']}")
    print(f"  Total recovery attempts:  {stats['total_attempts']}")
    print(f"  Recovered:                {stats['recovered']}")
    print(f"  Recovery rate:            {stats['recovery_rate']:.1%}")

    if stats["by_reason"]:
        print(f"\n  Breakdown by reason:")
        print(f"  {'reason':<24} {'attempts':>8} {'recovered':>10} {'rate':>7}")
        print(f"  {'-'*24} {'-'*8} {'-'*10} {'-'*7}")
        for reason, data in stats["by_reason"].items():
            print(
                f"  {reason:<24} {data['attempts']:>8} "
                f"{data['recovered']:>10} {data['recovery_rate']:>6.1%}"
            )

    print(f"\nPipeline complete. Data saved to {DB_PATH}")


if __name__ == "__main__":
    main()
