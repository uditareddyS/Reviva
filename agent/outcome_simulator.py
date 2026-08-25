"""
SIMULATED OUTCOME MODEL — FOR DEMO / PROTOTYPE PURPOSES ONLY
============================================================

This module simulates whether a recovery attempt "worked" to produce
believable outcome data for dashboards and demos. It does NOT make
real predictions about customer behavior. The probabilities here are
synthetic and chosen to produce a realistic-looking distribution for
the buildathon demo, not derived from any real data or model.

In production, this would be replaced by actual outcome tracking
(e.g. did the customer return and complete purchase within 24h?).
"""

import random


# ---------------------------------------------------------------------------
# Tunable constants
# ---------------------------------------------------------------------------

# Base recovery probability by drop-off reason
BASE_RECOVERY_PROB = {
    "price_hesitation": 0.35,
    "payment_failure": 0.55,
    "otp_timeout": 0.60,
    "distraction": 0.45,
    "shipping_cost_shock": 0.40,
    "unknown": 0.15,
}

# Fraction of non-recovered outcomes that are "no_response" vs "declined"
# (the remaining are "declined")
NO_RESPONSE_RATIO = 0.80

# Maximum probability adjustment from classification confidence
MAX_CONFIDENCE_BONUS = 0.10


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def simulate_outcome(
    session: dict,
    classification: dict,
    message: dict,
    seed: int = 42,
) -> str:
    """Simulate whether a recovery attempt "worked" for a given session.

    This is a deterministic simulation for demo purposes — NOT a real model.

    Args:
        session: session dict (unused currently, reserved for future tweaks).
        classification: dict with keys predicted_reason, confidence.
        message: dict with keys channel, message, tone.
        seed: random seed for reproducibility (override for testing).

    Returns:
        One of: "recovered", "declined", "no_response".
    """
    rng = random.Random(seed)

    # Look up base probability for this reason
    reason = classification.get("predicted_reason", "unknown")
    base_prob = BASE_RECOVERY_PROB.get(reason, BASE_RECOVERY_PROB["unknown"])

    # Adjust based on confidence: higher confidence → slightly better targeting
    confidence = classification.get("confidence", 0.5)
    confidence = max(0.0, min(1.0, confidence))
    adjustment = (confidence - 0.5) * 2 * MAX_CONFIDENCE_BONUS  # ranges from -0.1 to +0.1
    recovery_prob = max(0.0, min(1.0, base_prob + adjustment))

    # Roll the dice
    roll = rng.random()

    if roll < recovery_prob:
        return "recovered"

    # Not recovered — split between no_response and declined
    decline_roll = rng.random()
    if decline_roll < NO_RESPONSE_RATIO:
        return "no_response"
    else:
        return "declined"
