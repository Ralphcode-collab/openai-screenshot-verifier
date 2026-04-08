"""Decision logic tests — no OpenAI calls, fast and deterministic."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from verifier.parser import ParsedScreenshot, decide

NOW = datetime(2026, 4, 22, 14, 30, 0, tzinfo=timezone.utc)


def _ok_parsed(**overrides) -> ParsedScreenshot:
    base = dict(
        is_payment_screenshot=True,
        amount_uah=199.0,
        recipient_card_last4="9746",
        transfer_time_iso=(NOW - timedelta(minutes=5)).isoformat(),
        bank_hint="Monobank",
        confidence=0.92,
        warnings=[],
    )
    base.update(overrides)
    return ParsedScreenshot(**base)


def test_happy_path_auto_approve():
    d = decide(_ok_parsed(), expected_amount_uah=199, expected_recipient_card_last4="9746", now=NOW)
    assert d.action == "auto_approve"


def test_not_a_screenshot_rejected():
    d = decide(_ok_parsed(is_payment_screenshot=False), expected_amount_uah=199, now=NOW)
    assert d.action == "reject"
    assert "not a payment" in d.reason


def test_amount_mismatch_rejected():
    d = decide(_ok_parsed(amount_uah=100.0), expected_amount_uah=199, now=NOW)
    assert d.action == "reject"
    assert "amount mismatch" in d.reason


def test_amount_within_half_uah_tolerance_approved():
    d = decide(_ok_parsed(amount_uah=199.4), expected_amount_uah=199, expected_recipient_card_last4="9746", now=NOW)
    assert d.action == "auto_approve"


def test_recipient_mismatch_rejected():
    d = decide(_ok_parsed(recipient_card_last4="0000"),
               expected_amount_uah=199, expected_recipient_card_last4="9746", now=NOW)
    assert d.action == "reject"
    assert "recipient mismatch" in d.reason


def test_old_screenshot_rejected():
    d = decide(_ok_parsed(transfer_time_iso=(NOW - timedelta(days=2)).isoformat()),
               expected_amount_uah=199, expected_recipient_card_last4="9746", now=NOW)
    assert d.action == "reject"
    assert "too old" in d.reason


def test_future_screenshot_rejected():
    d = decide(_ok_parsed(transfer_time_iso=(NOW + timedelta(hours=2)).isoformat()),
               expected_amount_uah=199, expected_recipient_card_last4="9746", now=NOW)
    assert d.action == "reject"
    assert "future" in d.reason


def test_low_confidence_routed_to_review():
    d = decide(_ok_parsed(confidence=0.5),
               expected_amount_uah=199, expected_recipient_card_last4="9746", now=NOW,
               min_confidence=0.85)
    assert d.action == "review"
    assert "confidence" in d.reason


def test_warnings_routed_to_review():
    d = decide(_ok_parsed(warnings=["image looks edited"]),
               expected_amount_uah=199, expected_recipient_card_last4="9746", now=NOW)
    assert d.action == "review"
    assert "edited" in d.reason


def test_amount_missing_routed_to_review():
    d = decide(_ok_parsed(amount_uah=None),
               expected_amount_uah=199, expected_recipient_card_last4="9746", now=NOW)
    assert d.action == "review"
    assert "amount not extracted" in d.reason


@pytest.mark.parametrize(
    "raw_iso", ["definitely-not-a-date", "2026/04/22 14:30", ""]
)
def test_unparseable_timestamp_routed_to_review(raw_iso):
    d = decide(_ok_parsed(transfer_time_iso=raw_iso),
               expected_amount_uah=199, expected_recipient_card_last4="9746", now=NOW)
    if raw_iso:
        assert d.action == "review"
    else:
        assert d.action == "auto_approve"
