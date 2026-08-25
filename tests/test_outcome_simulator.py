"""
Tests for agent/outcome_simulator.py

Runs simulate_outcome 1000 times across varied sessions and prints
the overall distribution of outcomes plus recovery rate by reason.

Usage:
    py tests/test_outcome_simulator.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent.outcome_simulator import simulate_outcome, BASE_RECOVERY_PROB

# ---------------------------------------------------------------------------
# Test data — varied sessions, classifications, and messages
# ---------------------------------------------------------------------------

REASONS = list(BASE_RECOVERY_PROB.keys())

FAKE_SESSIONS = [
    {"stage_reached": "cart", "customer_segment": "new", "cart_value": 1200.0},
    {"stage_reached": "payment_method", "customer_segment": "returning", "cart_value": 3500.0},
    {"stage_reached": "shipping_address", "customer_segment": "new", "cart_value": 499.0},
    {"stage_reached": "otp_verification", "customer_segment": "returning", "cart_value": 899.0},
]

FAKE_MESSAGES = [
    {"channel": "email", "message": "Still thinking it over?", "tone": "friendly"},
    {"channel": "sms", "message": "Your payment didn't go through. Tap to retry.", "tone": "urgent"},
    {"channel": "whatsapp", "message": "Hey! Your cart is waiting.", "tone": "casual"},
]

CONFIDENCE_LEVELS = [0.3, 0.5, 0.7, 0.9]


def build_fake_classification(reason, confidence):
    return {
        "predicted_reason": reason,
        "confidence": confidence,
        "reasoning": "test",
    }


# ---------------------------------------------------------------------------
# Run 1000 simulations
# ---------------------------------------------------------------------------

def main():
    NUM_SIMULATIONS = 1000
    print(f"Running {NUM_SIMULATIONS} simulations...\n")

    overall_counts = {"recovered": 0, "declined": 0, "no_response": 0}
    by_reason = {r: {"recovered": 0, "declined": 0, "no_response": 0, "total": 0} for r in REASONS}

    for i in range(NUM_SIMULATIONS):
        # Cycle through reasons, sessions, messages, and confidence levels
        reason = REASONS[i % len(REASONS)]
        session = FAKE_SESSIONS[i % len(FAKE_SESSIONS)]
        message = FAKE_MESSAGES[i % len(FAKE_MESSAGES)]
        confidence = CONFIDENCE_LEVELS[i % len(CONFIDENCE_LEVELS)]

        classification = build_fake_classification(reason, confidence)

        outcome = simulate_outcome(session, classification, message, seed=i)

        overall_counts[outcome] += 1
        by_reason[reason][outcome] += 1
        by_reason[reason]["total"] += 1

    # Print overall distribution
    print("=" * 60)
    print("OVERALL DISTRIBUTION")
    print("=" * 60)
    for outcome in ("recovered", "declined", "no_response"):
        count = overall_counts[outcome]
        pct = count / NUM_SIMULATIONS * 100
        bar = "#" * int(pct / 2)
        print(f"  {outcome:<14} {count:>4}  ({pct:5.1f}%)  {bar}")

    total_recovered = overall_counts["recovered"]
    total_not_recovered = overall_counts["declined"] + overall_counts["no_response"]
    print(f"\n  Recovery rate: {total_recovered}/{NUM_SIMULATIONS} ({total_recovered/NUM_SIMULATIONS*100:.1f}%)")

    # Print breakdown by reason
    print(f"\n{'=' * 60}")
    print("RECOVERY RATE BY REASON")
    print("=" * 60)
    print(f"  {'reason':<24} {'recovered':>9} {'total':>6} {'rate':>7}  expected")
    print(f"  {'-'*24} {'-'*9} {'-'*6} {'-'*7}  {'-'*7}")

    for reason in REASONS:
        data = by_reason[reason]
        recovered = data["recovered"]
        total = data["total"]
        rate = recovered / total * 100 if total > 0 else 0
        expected = BASE_RECOVERY_PROB[reason] * 100
        print(f"  {reason:<24} {recovered:>9} {total:>6} {rate:6.1f}%  {expected:5.1f}%")

    # Print declined vs no_response ratio (should be ~80/20)
    print(f"\n{'=' * 60}")
    print("DECLINED vs NO_RESPONSE RATIO (target: 80/20)")
    print("=" * 60)
    nr = overall_counts["no_response"]
    dc = overall_counts["declined"]
    total_nr_dc = nr + dc
    if total_nr_dc > 0:
        print(f"  no_response: {nr}/{total_nr_dc} ({nr/total_nr_dc*100:.1f}%)")
        print(f"  declined:    {dc}/{total_nr_dc} ({dc/total_nr_dc*100:.1f}%)")

    print(f"\nDone. {NUM_SIMULATIONS} simulations completed.")


if __name__ == "__main__":
    main()
