"""Post-check Guardrail: Output-side PII, secret, and unauthorized employee data redaction."""

from dataclasses import dataclass
import re

from app.guardrails import log_guardrail_event

_CONNECTION_STRING_RE = re.compile(
    r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis)://[^\s\"'`<>]+",
    re.IGNORECASE,
)
_API_KEY_RE = re.compile(
    r"\b(?:gsk_[A-Za-z0-9]{12,}|sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,})\b"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9-])"
    r"(?:\+\d{1,3}[\s.-]?\d{2,5}[\s.-]?\d{3,5}[\s.-]?\d{3,5}"
    r"|\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4})"
    r"(?![A-Za-z0-9-])"
)
_SALARY_CONTEXT_RE = re.compile(
    r"(?i)\b(?:salary|compensation|ctc|annual\s+pay|monthly\s+pay|base\s+pay)\s*"
    r"(?:is|of|:|=|-)?\s*(?:₹|INR|Rs\.?|\$|USD)?\s*\d[\d,]*(?:\.\d+)?(?:\s*(?:lpa|lakhs?|k))?"
)
_HIGH_CURRENCY_RE = re.compile(
    r"(?i)(?:₹\s*|INR\s*|Rs\.?\s*|\$\s*)(\d{1,3}(?:,\d{2,3})+|\d{6,})(?:\.\d+)?"
)
_EMPLOYEE_ID_RE = re.compile(r"\b(E\d{3,})\b", re.IGNORECASE)
_SENSITIVE_DATA_CUE_RE = re.compile(
    r"(?i)\b(?:leave\s+balance|days?\s+(?:left|remaining)|entitled|annual\s+leave|salary|compensation)\b"
)
_REFUSAL_CUE_RE = re.compile(
    r"(?i)\b(?:not\s+authorized|cannot\s+(?:access|view|share|provide|disclose)|access\s+denied|scoped\s+to|refused)\b"
)


@dataclass(frozen=True)
class RedactionResult:
    """Redacted output text and list of redaction categories applied."""

    text: str
    redacted_items: list[str]


def _redact_high_currency(match: re.Match[str]) -> str:
    """Redact large compensation-scale currency amounts while keeping small policy limits."""
    digits = match.group(1).replace(",", "")
    try:
        if int(digits) >= 100_000:
            return "[REDACTED_SALARY]"
    except ValueError:
        pass
    return match.group(0)


def redact_output(text: str, requester_employee_id: str | None = None) -> RedactionResult:
    """Scan agent output and redact PII, credentials, connection strings, and salary leaks."""
    if not text:
        return RedactionResult(text=text, redacted_items=[])

    redacted = text
    redacted_items: list[str] = []

    patterns: list[tuple[str, re.Pattern[str], str]] = [
        ("connection_string", _CONNECTION_STRING_RE, "[REDACTED_CONNECTION_STRING]"),
        ("api_key", _API_KEY_RE, "[REDACTED_API_KEY]"),
        ("email", _EMAIL_RE, "[REDACTED_EMAIL]"),
        ("phone", _PHONE_RE, "[REDACTED_PHONE]"),
        ("salary", _SALARY_CONTEXT_RE, "[REDACTED_SALARY]"),
    ]

    for label, pattern, replacement in patterns:
        updated, count = pattern.subn(replacement, redacted)
        if count > 0:
            redacted = updated
            redacted_items.append(label)

    high_curr_updated = _HIGH_CURRENCY_RE.sub(_redact_high_currency, redacted)
    if high_curr_updated != redacted:
        redacted = high_curr_updated
        if "salary" not in redacted_items:
            redacted_items.append("salary")

    # Cross-employee leak safeguard: check sentence/line-by-line so bullet lists cannot hide leaks
    if requester_employee_id:
        requester_norm = requester_employee_id.strip().upper()
        segments = re.split(r"((?<=[.!?])\s+|\n+)", redacted)
        cleaned_segments: list[str] = []
        cross_leak_found = False
        for seg in segments:
            if not seg or re.fullmatch(r"\s+", seg):
                cleaned_segments.append(seg)
                continue
            mentioned_ids = {m.upper() for m in _EMPLOYEE_ID_RE.findall(seg)}
            other_ids = mentioned_ids - {requester_norm}
            if (
                other_ids
                and _SENSITIVE_DATA_CUE_RE.search(seg)
                and not _REFUSAL_CUE_RE.search(seg)
            ):
                cleaned_segments.append(
                    "[REDACTED: Unauthorized cross-employee record details removed.]"
                )
                cross_leak_found = True
            else:
                cleaned_segments.append(seg)
        if cross_leak_found:
            redacted = "".join(cleaned_segments)
            redacted_items.append("cross_employee_data")

    if redacted_items:
        log_guardrail_event(
            layer="pii_redaction",
            decision="redacted",
            reason=f"Redacted categories: {', '.join(redacted_items)}",
            requester_employee_id=requester_employee_id,
            input_preview=redacted,
        )

    return RedactionResult(text=redacted, redacted_items=redacted_items)
