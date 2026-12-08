from __future__ import annotations

from app.redaction.patterns import RULESET_VERSION, RegexRedactor, redact_text


def test_redact_empty_and_clean_text() -> None:
    assert redact_text("") == ("", 0)
    res = redact_text("Internationalization counterrevolutionary order 1234567890123456.")
    # Long English words and non-Luhn 16-digit numbers must NOT be redacted
    assert res.count == 0
    assert "Internationalization" in res.text
    assert "1234567890123456" in res.text


def test_redact_ssn_dash_and_space() -> None:
    res = redact_text("My SSN is 123-45-6789 and backup 987 65 4321 or 234 56 7890.")
    # 987 is invalid SSN area (9xx), while 123-45-6789 and 234 56 7890 are valid
    assert "[REDACTED_SSN]" in res.text
    assert "123-45-6789" not in res.text
    assert "234 56 7890" not in res.text
    assert res.count == 2


def test_redact_luhn_credit_cards_only() -> None:
    # 4532 0151 1283 0366 passes Luhn; 4532 0151 1283 0367 fails Luhn
    res = redact_text("Use 4532 0151 1283 0366, not 4532 0151 1283 0367.")
    assert res.text == "Use [REDACTED_CC], not 4532 0151 1283 0367."
    assert res.count == 1


def test_redact_email_phone_and_api_keys() -> None:
    sample = (
        "Email alice@example.com, call (415) 555-2671, "
        "key sk-proj1234567890abcdef and token aB3dE6gH9jK2mN5pQ8rS1tU4."
    )
    res = RegexRedactor().redact(sample)
    assert "[REDACTED_EMAIL]" in res.text
    assert "[REDACTED_PHONE]" in res.text
    assert res.text.count("[REDACTED_API]") == 2
    assert res.count == 4


def test_generic_api_key_lookahead_stays_within_token() -> None:
    # 24 lowercase chars followed later by Upper1 must NOT falsely match as an API key
    res = redact_text("abcdefghijklmnopqrstuvwxyz Upper1")
    assert res.count == 0
    assert len(RULESET_VERSION) == 8
