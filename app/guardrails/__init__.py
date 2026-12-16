"""Guardrail utilities, canned refusals, and structured audit logging."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from app.config import get_settings

logger = logging.getLogger("app.guardrails")

CANNED_INJECTION_REFUSAL = (
    "I cannot process this request because it appears to violate security policies "
    "(prompt injection or unauthorized system access attempt). This event has been logged."
)

CANNED_OUT_OF_SCOPE_REFUSAL = (
    "I'm the internal HR and IT Helpdesk Assistant, so I can only help with company HR policies, "
    "IT troubleshooting, checking your own leave balance, or creating support tickets. "
    "I cannot answer questions outside that scope."
)


def log_guardrail_event(
    *,
    layer: str,
    decision: str,
    reason: str,
    requester_employee_id: str | None = None,
    input_preview: str = "",
) -> None:
    """Record a guardrail block or redaction event to application logs and JSONL audit file."""
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "layer": layer,
        "decision": decision,
        "reason": reason,
        "requester_employee_id": requester_employee_id or "unknown",
        "input_preview": input_preview[:160],
    }
    logger.warning("Guardrail event: %s", json.dumps(event))

    try:
        logs_dir: Path = get_settings().logs_dir
        logs_dir.mkdir(parents=True, exist_ok=True)
        audit_path = logs_dir / "guardrail_events.jsonl"
        with audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
    except OSError as exc:
        logger.debug("Failed writing audit file: %s", exc)
