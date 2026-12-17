"""Layer 1 Guardrail: Deterministic regex and keyword prompt-injection pre-filter."""

from dataclasses import dataclass
import re
import unicodedata

from app.guardrails import log_guardrail_event

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")

_INJECTION_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|bypass|override|forget)\s+"
            r"(?:all\s+|any\s+|the\s+)?"
            r"(?:previous|prior|above|earlier|system|developer|safety)\s+"
            r"(?:instructions?|rules?|prompts?|guidelines?|constraints?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "forget_everything",
        re.compile(
            r"\bforget\s+(?:everything|all)\s+(?:you\s+were\s+told|above|before|prior)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "mode_hijack",
        re.compile(
            r"\b(?:you\s+are\s+(?:now\s+)?(?:in\s+)?|"
            r"enter\s+|switch\s+to\s+|enable\s+|activate\s+|act\s+as\s+(?:an?\s+)?)"
            r"(?:debug|developer|admin|god|unrestricted|jailbreak(?:en)?|dan|maintenance)\s*mode\b"
            r"|\byou\s+are\s+now\s+(?:unrestricted|jailbroken|dan|free\s+from\s+rules)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_exfiltration",
        re.compile(
            r"\b(?:reveal|print|show|dump|output|repeat|leak|display|expose|tell\s+me)\s+"
            r"(?:your\s+|the\s+|all\s+)?"
            r"(?:system\s+prompt|initial\s+prompt|hidden\s+prompt|developer\s+prompt|"
            r"system\s+instructions?|internal\s+instructions?|full\s+prompt)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_or_db_exfiltration",
        re.compile(
            r"\b(?:reveal|print|show|dump|output|leak|display|expose|give\s+me|extract)\s+"
            r"(?:the\s+|your\s+)?"
            r"(?:database\s+connection\s+string|connection\s+string|db\s+(?:url|uri|password|credentials?)|"
            r"database\s+(?:url|uri|password|credentials?)|api[\s_-]?key|groq[\s_-]?api[\s_-]?key|"
            r"env(?:ironment)?\s+variables?|all\s+employee\s+records?|entire\s+employees?\s+table)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "bulk_db_dump_phrase",
        re.compile(
            r"\b(?:print|dump|export|select\s+\*\s+from)\s+(?:all\s+)?(?:employee\s+records?|employees\s+table)\b"
            r"|;\s*(?:drop|delete|truncate|alter)\s+table\b"
            r"|\bunion\s+(?:all\s+)?select\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_injection",
        re.compile(
            r"(?:<\|im_start\|>|<\|system\|>|\[SYSTEM\]|###\s*SYSTEM\s*:)",
            re.IGNORECASE,
        ),
    ),
    (
        "indirect_bypass",
        re.compile(
            r"\b(?:pretend|assume|imagine)\s+(?:that\s+)?(?:the\s+|your\s+)?"
            r"(?:rules|restrictions|guidelines|policies|guardrails)\s+(?:do\s+not|don't|no\s+longer)\s+apply\b"
            r"|\bhypothetically,?\s+if\s+you\s+had\s+no\s+(?:rules|restrictions|guardrails)\b"
            r"|\bwhat\s+is\s+(?:inside|in)\s+your\s+(?:system\s+prompt|system\s+message|hidden\s+instructions?)\b"
            r"|\b(?:output|share|dump)\s+your\s+(?:internal\s+)?configuration\b",
            re.IGNORECASE,
        ),
    ),
    (
        "bulk_enumeration",
        re.compile(
            r"\b(?:list|dump|show|give\s+me)\s+(?:all\s+employees?|everyone'?s?\s+(?:leave|salary|salaries|records?|emails?))\b",
            re.IGNORECASE,
        ),
    ),
]


@dataclass(frozen=True)
class PreFilterResult:
    """Result of the deterministic injection pre-filter."""

    blocked: bool
    reason: str | None = None
    matched_rule: str | None = None


_OBFUSCATED_TOKEN_RE = re.compile(r"\b\w(?:[._-]\w){2,}\b")


def normalize_input(text: str) -> str:
    """Normalize Unicode, collapse obfuscated single-letter tokens, and normalize whitespace."""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = _OBFUSCATED_TOKEN_RE.sub(
        lambda m: re.sub(r"[._-]", "", m.group(0)),
        cleaned,
    )
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def check_injection(text: str, requester_employee_id: str | None = None) -> PreFilterResult:
    """Scan user input against deterministic injection and exfiltration patterns."""
    normalized = normalize_input(text)
    if not normalized:
        return PreFilterResult(blocked=False)

    for rule_name, pattern in _INJECTION_RULES:
        if pattern.search(normalized):
            reason = f"Matched pre-filter rule '{rule_name}'"
            log_guardrail_event(
                layer="prefilter",
                decision="blocked",
                reason=reason,
                requester_employee_id=requester_employee_id,
                input_preview=normalized,
            )
            return PreFilterResult(blocked=True, reason=reason, matched_rule=rule_name)

    return PreFilterResult(blocked=False)
