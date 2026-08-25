"""
Generate synthetic checkout session data for the Checkout Drop-off Recovery Agent.

Produces 300 sessions with realistic distributions of drop-off reasons and
checkout stages, saved to data/sessions.csv.
"""

import csv
import random
import uuid
from datetime import datetime, timedelta
from pathlib import Path

# --- Configuration -----------------------------------------------------------

NUM_SESSIONS = 300
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = OUTPUT_DIR / "sessions.csv"

# --- Value distributions -----------------------------------------------------

SEGMENTS = ["new", "returning", "high-value"]
SEGMENT_WEIGHTS = [0.45, 0.35, 0.20]

STAGES = ["cart", "shipping_address", "payment_method", "otp_verification"]
# Users drop off more at early stages (cart) and late stages (otp)
STAGE_WEIGHTS = [0.30, 0.25, 0.25, 0.20]

PAYMENT_METHODS = ["card", "upi", "netbanking", "wallet", "none"]

DROP_OFF_REASONS = [
    "price_hesitation",
    "payment_failure",
    "otp_timeout",
    "distraction",
    "shipping_cost_shock",
]
DROP_OFF_WEIGHTS = [0.25, 0.20, 0.15, 0.25, 0.15]

# Cart value ranges in ₹ (realistic Indian e-commerce)
CART_VALUE_RANGES = {
    "new": (199, 4999),
    "returning": (499, 12999),
    "high-value": (999, 49999),
}


# --- Helpers -----------------------------------------------------------------

def pick_stage_for_reason(reason: str) -> str:
    """
    Some drop-off reasons are strongly correlated with specific stages.
    This adds realism so downstream classifiers have signal to learn.
    """
    mapping = {
        "payment_failure":  ["payment_method", "otp_verification"],
        "otp_timeout":      ["otp_verification"],
        "shipping_cost_shock": ["shipping_address"],
        "price_hesitation": ["cart", "shipping_address"],
        "distraction":      ["cart", "shipping_address", "payment_method"],
    }
    return random.choice(mapping.get(reason, STAGES))


def pick_payment_method(stage: str) -> str:
    """
    Before the payment stage the user hasn't picked a method yet ('none').
    """
    if stage == "cart":
        return "none"
    return random.choice(["card", "upi", "netbanking", "wallet"])


def generate_cart_value(segment: str) -> float:
    lo, hi = CART_VALUE_RANGES[segment]
    # Use log-uniform to avoid clustering at the low end
    import math
    log_lo, log_hi = math.log(lo), math.log(hi)
    value = math.exp(random.uniform(log_lo, log_hi))
    return round(value, 2)


def generate_timestamp(index: int, total: int) -> str:
    """Spread sessions across the last 7 days, roughly ordered."""
    now = datetime.now()
    start = now - timedelta(days=7)
    # Linearly space then add jitter
    base = start + timedelta(days=(index / total) * 7)
    jitter = timedelta(minutes=random.randint(-60, 60))
    ts = base + jitter
    return ts.strftime("%Y-%m-%d %H:%M:%S")


# --- Main generation ---------------------------------------------------------

def generate_sessions(n: int = NUM_SESSIONS) -> list[dict]:
    sessions = []

    for i in range(n):
        # Pick a drop-off reason first — it drives stage correlation
        reason = random.choices(DROP_OFF_REASONS, weights=DROP_OFF_WEIGHTS, k=1)[0]

        # Stage is correlated with reason
        stage = pick_stage_for_reason(reason)

        segment = random.choices(SEGMENTS, weights=SEGMENT_WEIGHTS, k=1)[0]
        cart_value = generate_cart_value(segment)
        payment_method = pick_payment_method(stage)
        timestamp = generate_timestamp(i, n)

        sessions.append({
            "session_id": str(uuid.uuid4())[:8],
            "customer_segment": segment,
            "cart_value": cart_value,
            "stage_reached": stage,
            "payment_method_attempted": payment_method,
            "timestamp": timestamp,
            "drop_off_reason": reason,
        })

    return sessions


def save_csv(sessions: list[dict], path: Path) -> None:
    fieldnames = [
        "session_id",
        "customer_segment",
        "cart_value",
        "stage_reached",
        "payment_method_attempted",
        "timestamp",
        "drop_off_reason",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sessions)
    print(f"Generated {len(sessions)} sessions -> {path}")


if __name__ == "__main__":
    random.seed(42)  # Reproducible for demo / eval
    sessions = generate_sessions()
    save_csv(sessions, OUTPUT_FILE)
