"""
Personalized recovery message generator using LangChain LLM.

Given a checkout session and its classified drop-off reason,
generates a short, personalized recovery message to win the customer back.
"""

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from agent.classifier import _get_llm

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CHANNELS = ["email", "sms", "whatsapp"]

REASON_CHANNEL_MAP = {
    "price_hesitation": "email",
    "payment_failure": "sms",
    "otp_timeout": "sms",
    "distraction": "whatsapp",
    "shipping_cost_shock": "email",
}

REASON_TONE_MAP = {
    "price_hesitation": "friendly",
    "payment_failure": "urgent",
    "otp_timeout": "helpful",
    "distraction": "casual",
    "shipping_cost_shock": "reassuring",
}

SYSTEM_PROMPT = """\
You are a recovery messaging expert for an e-commerce checkout flow.

Your job is to write a short, personalized recovery message for a customer
who dropped off during checkout. The message should:
- Reference the specific drop-off reason naturally (not like a generic template)
- Be persuasive but not pushy
- Never include fake discount codes, fake percentages, or fake numbers
- Keep offers vague if mentioning pricing ("a special rate", "exclusive offer")
- Sound human and natural, not robotic

CRITICAL LENGTH RULES (these are hard limits):
- SMS or WhatsApp: 160 characters MAXIMUM (including spaces)
- Email: 60 words MAXIMUM (including a subject-line-style opener as the first line)

For email, the first line should read like a subject line or opener
(e.g. "Still thinking it over?") followed by a short body.

Return ONLY a JSON object with these exact keys:
  "message": the recovery message text (respect the length limit above)
  "tone": one of "friendly", "urgent", "helpful", "casual", "reassuring", "generic"

Return ONLY the JSON object. No markdown fences, no extra text."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_response(text: str) -> dict:
    """Extract the JSON object from the LLM response, tolerating common LLM quirks."""
    cleaned = text.strip()

    # Strip think tags (Qwen models)
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()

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
        raise ValueError(f"Could not parse JSON from LLM response: {repr(text[:300])}")

    # Validate and return
    message = str(data.get("message", "")).strip()
    tone = str(data.get("tone", "generic")).strip().lower()
    if tone not in ("friendly", "urgent", "helpful", "casual", "reassuring", "generic"):
        tone = "generic"

    return {"message": message, "tone": tone}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_recovery_message(session: dict, classification: dict) -> dict:
    """Generate a personalized recovery message for a dropped-off customer.

    Args:
        session: dict with keys stage_reached, customer_segment, cart_value,
                 payment_method_attempted, timestamp.
        classification: dict with keys predicted_reason, confidence, reasoning
                        (output of classify_dropoff).

    Returns:
        dict with keys: channel, message, tone.
    """
    fallback = {
        "channel": "email",
        "message": "We noticed you didn't finish checkout. Come back anytime!",
        "tone": "generic",
    }

    try:
        predicted_reason = classification.get("predicted_reason", "distraction")
        confidence = classification.get("confidence", 1.0)

        # Pick channel based on reason
        channel = REASON_CHANNEL_MAP.get(predicted_reason, "email")

        # Determine tone
        if confidence < 0.5:
            tone_hint = "generic"
        else:
            tone_hint = REASON_TONE_MAP.get(predicted_reason, "friendly")

        # Determine character limit for the prompt
        char_limit = "160 characters" if channel in ("sms", "whatsapp") else "60 words"

        # Build session summary
        session_text = (
            f"Stage: {session.get('stage_reached', 'unknown')} | "
            f"Segment: {session.get('customer_segment', 'unknown')} | "
            f"Cart value: {session.get('cart_value', 'unknown')} | "
            f"Payment method: {session.get('payment_method_attempted', 'none')}"
        )

        # Build classification context
        if confidence < 0.5:
            context = (
                f"The classification is low-confidence ({confidence:.0%}), "
                "so keep the message neutral and not overly specific to the reason. "
                "Use a generic tone."
            )
        else:
            context = (
                f"The drop-off reason is '{predicted_reason}' "
                f"with {confidence:.0%} confidence. "
                f"Use a '{tone_hint}' tone."
            )

        user_prompt = (
            f"Channel: {channel.upper()}\n"
            f"Length limit: {char_limit}\n\n"
            f"Session: {session_text}\n\n"
            f"{context}\n\n"
            f"Write the recovery message now."
        )

        llm = _get_llm()
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        response = llm.invoke(messages)
        text = response.content
        if isinstance(text, list):
            text = text[0].get("text", "") if isinstance(text[0], dict) else str(text[0])

        parsed = _parse_response(text)

        # Use the determined tone if the LLM returned "generic" but confidence was high
        tone = parsed["tone"]
        if confidence >= 0.5 and tone == "generic":
            tone = tone_hint

        return {
            "channel": channel,
            "message": parsed["message"],
            "tone": tone,
        }

    except Exception as e:
        print(f"DEBUG ERROR (message_generator): {e}")
        return {**fallback, "message": f"We noticed you didn't finish checkout. Come back anytime! ({e})"}
