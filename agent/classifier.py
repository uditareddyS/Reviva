"""
Drop-off reason classifier using LangChain + Google Gemini.

Given a checkout session (without the ground-truth label), infers why
the customer abandoned the checkout. Returns a prediction with confidence
score and reasoning.
"""

import json
import os
import re

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REASONS = [
    "price_hesitation",
    "payment_failure",
    "otp_timeout",
    "distraction",
    "shipping_cost_shock",
]

SYSTEM_PROMPT = """\
You are an expert e-commerce analyst. Your job is to classify why a
customer dropped off during checkout based on the session data provided.

Possible drop-off reasons:
- price_hesitation: customer hesitated due to high cart total or perceived value
- payment_failure: technical failure during payment processing
- otp_timeout: OTP verification timed out or was abandoned
- distraction: customer got distracted and simply left
- shipping_cost_shock: customer saw unexpected shipping costs and abandoned

You must reason step-by-step, then return ONLY a JSON object with these
exact keys:
  "predicted_reason": one of the five reasons above,
  "confidence": a float between 0 and 1,
  "reasoning": a brief explanation of your reasoning

Return ONLY the JSON object. No markdown fences, no extra text."""

FEW_SHOT = [
    # Example 1 — clear price hesitation
    {
        "input": (
            "Stage: cart | Segment: new | Cart value: 8999.00 | "
            "Payment method: none | Timestamp: 2026-08-20 10:15:00"
        ),
        "output": (
            '{"predicted_reason": "price_hesitation", '
            '"confidence": 0.88, '
            '"reasoning": "High cart value for a new customer, dropped at '
            'cart stage before entering any payment details. Most likely '
            'hesitated on price."}'
        ),
    },
    # Example 2 — payment failure
    {
        "input": (
            "Stage: otp_verification | Segment: returning | Cart value: 2350.00 | "
            "Payment method: card | Timestamp: 2026-08-20 14:32:00"
        ),
        "output": (
            '{"predicted_reason": "payment_failure", '
            '"confidence": 0.82, '
            '"reasoning": "Customer reached OTP verification with a card payment '
            'attempt but dropped off. Returning customer unlikely to abandon at '
            'this stage unless the card payment failed or the OTP flow broke."}'
        ),
    },
    # Example 3 — shipping cost shock
    {
        "input": (
            "Stage: shipping_address | Segment: new | Cart value: 499.00 | "
            "Payment method: none | Timestamp: 2026-08-20 18:45:00"
        ),
        "output": (
            '{"predicted_reason": "shipping_cost_shock", '
            '"confidence": 0.79, '
            '"reasoning": "Low cart value, new customer, dropped right at the '
            'shipping address stage where shipping costs are typically revealed. '
            'Likely saw high shipping relative to the item price and left."}'
        ),
    },
]


# ---------------------------------------------------------------------------
# LLM setup
# ---------------------------------------------------------------------------

def _get_llm():
    """Instantiate the LLM based on the PROVIDER env variable."""
    provider = os.getenv("PROVIDER", "groq")
    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY", "")
        return ChatGroq(
            model="qwen/qwen3.6-27b",
            groq_api_key=api_key,
            temperature=0.0,
            max_tokens=4096,
        )
    # Default: Gemini
    api_key = os.getenv("GOOGLE_API_KEY", "")
    return ChatGoogleGenerativeAI(
        model="gemini-3.6-flash",
        google_api_key=api_key,
        temperature=0.0,
        max_tokens=512,
    )


def _format_session(session: dict) -> str:
    """Turn a session dict into the short string form used in the prompt."""
    return (
        f"Stage: {session['stage_reached']} | "
        f"Segment: {session['customer_segment']} | "
        f"Cart value: {session['cart_value']} | "
        f"Payment method: {session['payment_method_attempted']} | "
        f"Timestamp: {session['timestamp']}"
    )


def _parse_response(text: str) -> dict:
    """Extract the JSON object from the LLM response, tolerating common LLM quirks."""
    cleaned = text.strip()

    # Strip markdown code fences if present
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()

    data = None

    # Attempt 1: direct parse
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Attempt 2: extract first JSON object with regex
    if data is None:
        match = re.search(r"\{[^{}]*\}", cleaned, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
            except json.JSONDecodeError:
                pass

    # Attempt 3: fix common LLM quirks (smart quotes -> straight quotes)
    if data is None:
        fixed = cleaned.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")
        try:
            data = json.loads(fixed)
        except json.JSONDecodeError:
            pass

    if data is None:
        raise ValueError(f"Could not parse JSON from LLM response: {repr(text[:200])}")

    # Validate required keys
    reason = data.get("predicted_reason", "")
    if reason not in REASONS:
        reason = REASONS[0]  # fallback to first reason

    confidence = float(data.get("confidence", 0.5))
    confidence = max(0.0, min(1.0, confidence))  # clamp

    return {
        "predicted_reason": reason,
        "confidence": confidence,
        "reasoning": str(data.get("reasoning", "")),
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def classify_dropoff(session: dict) -> dict:
    """Classify why a customer dropped off.

    Args:
        session: dict with keys stage_reached, customer_segment, cart_value,
                 payment_method_attempted, timestamp.

    Returns:
        dict with keys: predicted_reason, confidence, reasoning.
        If confidence < 0.5, the caller should flag this as low-confidence.
    """
    fallback = {
        "predicted_reason": "unknown",
        "confidence": 0.0,
        "reasoning": "classification failed",
    }

    try:
        llm = _get_llm()
        session_text = _format_session(session)

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
        ]
        for ex in FEW_SHOT:
            messages.append(HumanMessage(content=ex["input"]))
            messages.append(HumanMessage(content=ex["output"]))
        messages.append(HumanMessage(content=session_text))

        response = llm.invoke(messages)
        # Gemini returns AIMessage; .content may be str or list
        text = response.content
        if isinstance(text, list):
            text = text[0].get("text", "") if isinstance(text[0], dict) else str(text[0])
        return _parse_response(text)

    except Exception as e:
        print(f"DEBUG ERROR: {e}")
        return {**fallback, "reasoning": f"classification failed: {e}"}