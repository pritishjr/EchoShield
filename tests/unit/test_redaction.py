from __future__ import annotations

from app.redaction.patterns import RULESET_VERSION, redact_text


def test_redact_empty_and_clean_text() -> None:
    assert redact_text("") == ("", 0)
    res = redact_text("Internationalization counterrevolutionary order 1234567890123456.")
    # Long English words and non-Luhn 16-digit numbers must NOT be redacted
    assert res.count == 0
    assert "Internationalization" in res.text
    assert "1234567890123456" in res.text


def test_redact_ssn_dash_space_and_hyphen_boundaries() -> None:
    res = redact_text(
        "SSN 123-45-6789 and 234 56 7890, "
        "but not 987 65 4321, 999-123-45-6789, or 123-45-6789-0001."
    )
    assert res.text == (
        "SSN [REDACTED_SSN] and [REDACTED_SSN], "
        "but not 987 65 4321, 999-123-45-6789, or 123-45-6789-0001."
    )
    assert res.count == 2


def test_redact_luhn_credit_cards_only() -> None:
    # 4532 0151 1283 0366 passes Luhn; 4532 0151 1283 0367 fails Luhn
    res = redact_text("Use 4532 0151 1283 0366, not 4532 0151 1283 0367.")
    assert res.text == "Use [REDACTED_CC], not 4532 0151 1283 0367."
    assert res.count == 1


def test_redact_email_phone_and_api_keys() -> None:
    sample = (
        "Email alice@example.com, call (415) 555-2671 or (415)555-2671, not ID-415-555-2671, "
        "key sk-proj1234567890abcdef and token aB3dE6gH9jK2mN5pQ8rS1tU4."
    )
    res = redact_text(sample)
    assert "[REDACTED_EMAIL]" in res.text
    assert res.text.count("[REDACTED_PHONE]") == 2
    assert "ID-415-555-2671" in res.text
    assert res.text.count("[REDACTED_API]") == 2
    assert res.count == 5


def test_generic_api_key_lookahead_stays_within_token() -> None:
    # 24 lowercase chars followed later by Upper1 must NOT falsely match as an API key
    res = redact_text("abcdefghijklmnopqrstuvwxyz Upper1")
    assert res.count == 0
    assert len(RULESET_VERSION) == 8


def test_redact_spoken_emails_from_asr() -> None:
    res = redact_text(
        "My email is Alice, at example.com or bob at mail dot acme dot org, "
        "or Pritishatgmail.com and alice_99atproton.me, meet me at 5pm."
    )
    assert (
        res.text == "My email is [REDACTED_EMAIL] or [REDACTED_EMAIL], "
        "or [REDACTED_EMAIL] and [REDACTED_EMAIL], meet me at 5pm."
    )
    assert res.count == 4


def test_redact_contextual_bare_phone_skips_order_ids() -> None:
    res = redact_text(
        "My phone number is 0123456789, call me at +91 9876543210, "
        "not order number 1234567890 or phone ID-0123456789."
    )
    assert (
        res.text == "My phone number is [REDACTED_PHONE], call me at [REDACTED_PHONE], "
        "not order number 1234567890 or phone ID-0123456789."
    )
    assert res.count == 2
