"""
Tests for agent/stopping_rules.py

Usage:
    py tests/test_stopping_rules.py
"""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent.stopping_rules import (
    can_send_recovery,
    hard_stop_check,
    max_attempts_check,
    cooldown_check,
    COOLDOWN_HOURS,
)

SESSION_ID = "test-session-001"
NOW = datetime(2026, 8, 25, 12, 0, 0, tzinfo=timezone.utc)


def make_attempt(session_id=SESSION_ID, hours_ago=1, outcome="pending"):
    """Helper to create a history entry."""
    return {
        "session_id": session_id,
        "sent_at": NOW - timedelta(hours=hours_ago),
        "channel": "email",
        "outcome": outcome,
    }


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

def test_no_history_allows():
    """No past attempts → should allow."""
    result = can_send_recovery(SESSION_ID, [], now=NOW)
    assert result["allowed"] is True, f"Expected allowed=True, got {result}"
    assert result["reason"] == "within bounds", f"Expected 'within bounds', got {result['reason']}"
    return "PASS"


def test_cooldown_blocks_within_window():
    """One past attempt 2h ago → should block on cooldown."""
    history = [make_attempt(hours_ago=2)]
    result = can_send_recovery(SESSION_ID, history, now=NOW)
    assert result["allowed"] is False, f"Expected allowed=False, got {result}"
    assert "cooldown_check" in result["reason"], f"Expected cooldown_check in reason, got {result['reason']}"
    return "PASS"


def test_cooldown_allows_after_window():
    """One past attempt 8h ago (>6h) → should allow."""
    history = [make_attempt(hours_ago=8)]
    result = can_send_recovery(SESSION_ID, history, now=NOW)
    assert result["allowed"] is True, f"Expected allowed=True, got {result}"
    return "PASS"


def test_max_attempts_blocks_at_limit():
    """Two past attempts → should block on max_attempts."""
    history = [
        make_attempt(hours_ago=10, outcome="no_response"),
        make_attempt(hours_ago=8, outcome="pending"),
    ]
    result = can_send_recovery(SESSION_ID, history, now=NOW)
    assert result["allowed"] is False, f"Expected allowed=False, got {result}"
    assert "max_attempts_check" in result["reason"], f"Expected max_attempts_check in reason, got {result['reason']}"
    return "PASS"


def test_hard_stop_blocks_on_recovered():
    """One past attempt with outcome 'recovered' → should block on hard_stop."""
    history = [make_attempt(hours_ago=1, outcome="recovered")]
    result = can_send_recovery(SESSION_ID, history, now=NOW)
    assert result["allowed"] is False, f"Expected allowed=False, got {result}"
    assert "hard_stop_check" in result["reason"], f"Expected hard_stop_check in reason, got {result['reason']}"
    assert "recovered" in result["reason"], f"Expected 'recovered' in reason, got {result['reason']}"
    return "PASS"


def test_hard_stop_blocks_on_declined():
    """One past attempt with outcome 'declined' → should block on hard_stop."""
    history = [make_attempt(hours_ago=1, outcome="declined")]
    result = can_send_recovery(SESSION_ID, history, now=NOW)
    assert result["allowed"] is False, f"Expected allowed=False, got {result}"
    assert "hard_stop_check" in result["reason"], f"Expected hard_stop_check in reason, got {result['reason']}"
    return "PASS"


def test_different_session_ids_independent():
    """History for a different session should not affect this session."""
    other_history = [
        make_attempt(session_id="other-session", hours_ago=1),
        make_attempt(session_id="other-session", hours_ago=2),
    ]
    result = can_send_recovery(SESSION_ID, other_history, now=NOW)
    assert result["allowed"] is True, f"Expected allowed=True, got {result}"
    return "PASS"


# ---------------------------------------------------------------------------
# Run all tests
# ---------------------------------------------------------------------------

ALL_TESTS = [
    ("no_history_allows", test_no_history_allows),
    ("cooldown_blocks_within_window", test_cooldown_blocks_within_window),
    ("cooldown_allows_after_window", test_cooldown_allows_after_window),
    ("max_attempts_blocks_at_limit", test_max_attempts_blocks_at_limit),
    ("hard_stop_blocks_on_recovered", test_hard_stop_blocks_on_recovered),
    ("hard_stop_blocks_on_declined", test_hard_stop_blocks_on_declined),
    ("different_session_ids_independent", test_different_session_ids_independent),
]


def main():
    print(f"Running {len(ALL_TESTS)} tests for stopping_rules...\n")
    passed = 0
    failed = 0
    for name, fn in ALL_TESTS:
        try:
            result = fn()
            print(f"  PASS {name}: {result}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL {name}: {e}")
            failed += 1
        except Exception as e:
            print(f"  ERROR {name}: {e}")
            failed += 1

    print(f"\n{'=' * 50}")
    print(f"Results: {passed} passed, {failed} failed, {len(ALL_TESTS)} total")
    if failed == 0:
        print("All tests passed!")
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
