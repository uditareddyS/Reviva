"""
Deterministic stopping rules for recovery message delivery.

Pure logic — no LLM calls. Each rule is a separate, named function
that can be tested and inspected individually. can_send_recovery()
evaluates them in order and returns a clear allow/block decision.
"""

from datetime import datetime, timedelta, timezone

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_ATTEMPTS = 2
COOLDOWN_HOURS = 6

# Terminal outcomes — once seen, never send again
TERMINAL_OUTCOMES = {"recovered", "declined"}


# ---------------------------------------------------------------------------
# Individual rule checks
# ---------------------------------------------------------------------------

def hard_stop_check(session_id: str, history: list[dict]) -> dict | None:
    """Check if any past attempt has a terminal outcome.

    Returns None if the rule passes, or a block dict if it fails.
    """
    for attempt in history:
        if attempt.get("session_id") != session_id:
            continue
        outcome = attempt.get("outcome", "")
        if outcome in TERMINAL_OUTCOMES:
            return {
                "allowed": False,
                "reason": f"blocked: hard_stop_check (past outcome '{outcome}' is terminal)",
            }
    return None


def max_attempts_check(session_id: str, history: list[dict]) -> dict | None:
    """Check if the session has used all allowed recovery attempts.

    Returns None if the rule passes, or a block dict if it fails.
    """
    count = sum(1 for a in history if a.get("session_id") == session_id)
    if count >= MAX_ATTEMPTS:
        return {
            "allowed": False,
            "reason": f"blocked: max_attempts_check ({count}/{MAX_ATTEMPTS} used)",
        }
    return None


def cooldown_check(session_id: str, history: list[dict], now: datetime | None = None) -> dict | None:
    """Check if enough time has passed since the last attempt.

    Returns None if the rule passes, or a block dict if it fails.
    Optional `now` parameter for deterministic testing.
    """
    if now is None:
        now = datetime.now(timezone.utc)

    session_attempts = [a for a in history if a.get("session_id") == session_id]
    if not session_attempts:
        return None

    # Find the most recent attempt
    latest = max(session_attempts, key=lambda a: a.get("sent_at", datetime.min.replace(tzinfo=timezone.utc)))
    sent_at = latest.get("sent_at", datetime.min.replace(tzinfo=timezone.utc))

    # Ensure both are timezone-aware for comparison
    if sent_at.tzinfo is None:
        sent_at = sent_at.replace(tzinfo=timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    elapsed = now - sent_at
    cooldown = timedelta(hours=COOLDOWN_HOURS)

    if elapsed < cooldown:
        remaining = cooldown - elapsed
        hours_left = remaining.total_seconds() / 3600
        return {
            "allowed": False,
            "reason": f"blocked: cooldown_check ({hours_left:.1f}h remaining of {COOLDOWN_HOURS}h cooldown)",
        }
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def can_send_recovery(session_id: str, history: list[dict], now: datetime | None = None) -> dict:
    """Evaluate all stopping rules and return whether a recovery message is allowed.

    Rules are checked in priority order:
      1. hard_stop — terminal outcomes (recovered/declined) → never send again
      2. max_attempts — cap total attempts at MAX_ATTEMPTS
      3. cooldown — enforce minimum time between attempts

    Args:
        session_id: the session to check.
        history: list of past recovery attempts, each with keys
                 session_id, sent_at (datetime), channel, outcome.
        now: optional datetime for deterministic testing (defaults to utcnow).

    Returns:
        {"allowed": bool, "reason": str}
    """
    # Check rules in priority order; first failure wins
    for check in [
        lambda: hard_stop_check(session_id, history),
        lambda: max_attempts_check(session_id, history),
        lambda: cooldown_check(session_id, history, now),
    ]:
        result = check()
        if result is not None:
            return result

    return {"allowed": True, "reason": "within bounds"}
