from __future__ import annotations

import hashlib
import re
from typing import NamedTuple


class RedactionResult(NamedTuple):
    text: str
    count: int


EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# shortcut: matches "<word> at <domain>.<tld>" for ASR transcripts ("Alice at example.com");
# phrases like "look at example.com" also redact — upgrade to NER if false positives matter.
SPOKEN_EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+,?\s+at\s+[A-Za-z0-9-]+"
    r"(?:(?:\s+dot\s+|\.)[A-Za-z0-9-]+)*(?:\s+dot\s+|\.)[A-Za-z]{2,}\b",
    re.IGNORECASE,
)
# shortcut: matches glued ASR emails like "Pritishatgmail.com" for common providers only;
# custom domains without spaces around "at" won't match — upgrade to NER if needed.
GLUED_SPOKEN_EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+at(?:(?:gmail|yahoo|outlook|hotmail|icloud|protonmail|live)\.com|proton\.me)\b",
    re.IGNORECASE,
)
API_KEY_PREFIXED_PATTERN = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    r"|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|xox[baprs]-[0-9A-Za-z-]{10,})\b"
)
# High-entropy opaque token: >=24 chars containing upper, lower, and digit
API_KEY_GENERIC_PATTERN = re.compile(
    r"\b(?=[A-Za-z0-9_-]{24,}\b)"
    r"(?=[A-Za-z0-9_-]*[a-z])(?=[A-Za-z0-9_-]*[A-Z])(?=[A-Za-z0-9_-]*\d)"
    r"[A-Za-z0-9_-]+\b"
)
CC_CANDIDATE_PATTERN = re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)")
SSN_PATTERN = re.compile(
    r"(?<![\w-])(?!000|666|9\d{2})\d{3}[- ](?!00)\d{2}[- ](?!0000)\d{4}(?![\w-])"
)
PHONE_PATTERN = re.compile(
    r"(?<![\w-])(?:\+?\d{1,3}[-.\s]?)?(?:\(\d{3}\)[-.\s]?|\d{3}[-.\s])\d{3}[-.\s]\d{4}(?![\w-])"
)
# shortcut: bare 10-digit numbers only redact near phone keywords to skip order/account IDs;
# unformatted phone numbers stated without context won't match — upgrade to NER if needed.
CONTEXTUAL_PHONE_PATTERN = re.compile(
    r"(\b(?:phone|mobile|cell|tel|telephone|call|whatsapp|text|reach)\b[^\d+\n]{0,20})"
    r"(?<![\w-])(?:\+?\d{1,3}[-.\s]?)?\d{10}(?![\w-])",
    re.IGNORECASE,
)


def _luhn_valid(digits: str) -> bool:
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        n = ord(ch) - 48
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _compute_ruleset_version() -> str:
    spec = "|".join(
        p.pattern
        for p in (
            EMAIL_PATTERN,
            SPOKEN_EMAIL_PATTERN,
            GLUED_SPOKEN_EMAIL_PATTERN,
            API_KEY_PREFIXED_PATTERN,
            API_KEY_GENERIC_PATTERN,
            CC_CANDIDATE_PATTERN,
            SSN_PATTERN,
            PHONE_PATTERN,
            CONTEXTUAL_PHONE_PATTERN,
        )
    )
    return hashlib.sha256(spec.encode("utf-8")).hexdigest()[:8]


RULESET_VERSION: str = _compute_ruleset_version()


def redact_text(text: str) -> RedactionResult:
    """Deterministic sub-ms PII redactor returning redacted text and match count."""
    if not text:
        return RedactionResult(text=text, count=0)

    total = 0

    text, n = EMAIL_PATTERN.subn("[REDACTED_EMAIL]", text)
    total += n

    text, n = SPOKEN_EMAIL_PATTERN.subn("[REDACTED_EMAIL]", text)
    total += n

    text, n = GLUED_SPOKEN_EMAIL_PATTERN.subn("[REDACTED_EMAIL]", text)
    total += n

    text, n = API_KEY_PREFIXED_PATTERN.subn("[REDACTED_API]", text)
    total += n

    text, n = API_KEY_GENERIC_PATTERN.subn("[REDACTED_API]", text)
    total += n

    cc_count = 0

    def _replace_cc(match: re.Match[str]) -> str:
        nonlocal cc_count
        raw = match.group(0)
        digits = "".join(ch for ch in raw if ch.isdigit())
        if 13 <= len(digits) <= 19 and _luhn_valid(digits):
            cc_count += 1
            return "[REDACTED_CC]"
        return raw

    text = CC_CANDIDATE_PATTERN.sub(_replace_cc, text)
    total += cc_count

    text, n = SSN_PATTERN.subn("[REDACTED_SSN]", text)
    total += n

    text, n = PHONE_PATTERN.subn("[REDACTED_PHONE]", text)
    total += n

    text, n = CONTEXTUAL_PHONE_PATTERN.subn(r"\1[REDACTED_PHONE]", text)
    total += n

    return RedactionResult(text=text, count=total)
