"""Pydantic model for parsed screenshots + decision logic.

Decision logic is intentionally separate from the OpenAI call so it can be
unit-tested without any network or API key.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel, Field


class ParsedScreenshot(BaseModel):
    """Structured output of GPT-4 Vision verification call."""

    is_payment_screenshot: bool = Field(
        description="False if the image is clearly not a payment receipt"
    )
    amount_uah: float | None = Field(
        default=None,
        description="Transferred amount in UAH; None if unreadable",
    )
    recipient_card_last4: str | None = Field(
        default=None,
        description="Last 4 digits of the recipient card; None if unreadable",
    )
    transfer_time_iso: str | None = Field(
        default=None,
        description="ISO-8601 timestamp of the transfer; None if unreadable",
    )
    bank_hint: str | None = Field(
        default=None,
        description="Detected sending bank (Monobank, PrivatBank, etc.)",
    )
    confidence: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="Overall confidence the extracted data is correct",
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Free-form warnings: 'image looks edited', 'low quality', etc.",
    )


DecisionAction = Literal["auto_approve", "review", "reject"]


@dataclass(frozen=True)
class Decision:
    action: DecisionAction
    reason: str

    def __str__(self) -> str:
        return f"{self.action}: {self.reason}"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_iso(s: str) -> datetime | None:
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except (ValueError, TypeError):
        return None


def decide(
    parsed: ParsedScreenshot,
    *,
    expected_amount_uah: float,
    expected_recipient_card_last4: str | None = None,
    min_confidence: float | None = None,
    max_age_hours: int | None = None,
    now: datetime | None = None,
) -> Decision:
    """Turn a parsed screenshot into auto_approve / review / reject.

    Defaults (overridable via env):
      MIN_CONFIDENCE_AUTO_APPROVE = 0.85
      MAX_TIMESTAMP_AGE_HOURS = 24
    """
    min_conf = (
        min_confidence
        if min_confidence is not None
        else float(os.environ.get("MIN_CONFIDENCE_AUTO_APPROVE", "0.85"))
    )
    max_age = (
        max_age_hours
        if max_age_hours is not None
        else int(os.environ.get("MAX_TIMESTAMP_AGE_HOURS", "24"))
    )
    current_time = now or _utc_now()

    if not parsed.is_payment_screenshot:
        return Decision("reject", "not a payment screenshot")

    if parsed.warnings:
        return Decision("review", f"warnings: {', '.join(parsed.warnings)}")

    if parsed.amount_uah is None:
        return Decision("review", "amount not extracted")

    if abs(parsed.amount_uah - expected_amount_uah) > 0.5:
        return Decision(
            "reject",
            f"amount mismatch: got {parsed.amount_uah}, expected {expected_amount_uah}",
        )

    if expected_recipient_card_last4 is not None:
        if parsed.recipient_card_last4 != expected_recipient_card_last4:
            return Decision(
                "reject",
                f"recipient mismatch: got *{parsed.recipient_card_last4}, "
                f"expected *{expected_recipient_card_last4}",
            )

    if parsed.transfer_time_iso:
        ts = _parse_iso(parsed.transfer_time_iso)
        if ts is None:
            return Decision("review", "timestamp unparseable")
        age = current_time - ts
        if age > timedelta(hours=max_age):
            return Decision("reject", f"timestamp too old ({age.total_seconds()/3600:.1f}h)")
        if age < timedelta(hours=-1):
            return Decision("reject", "timestamp in the future")

    if parsed.confidence < min_conf:
        return Decision(
            "review", f"low confidence {parsed.confidence:.2f} < {min_conf:.2f}"
        )

    return Decision("auto_approve", "all checks passed")
