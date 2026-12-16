"""Mock support ticket creation tool backed by Postgres with JSON file fallback."""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any
import uuid

import psycopg

from app.config import get_settings

logger = logging.getLogger("app.tools.create_ticket")

_VALID_CATEGORIES = {"IT", "HR", "ACCESS", "HARDWARE", "OTHER"}
_VALID_PRIORITIES = {"low", "medium", "high", "urgent"}


def create_ticket(
    requester_employee_id: str,
    summary: str,
    description: str,
    category: str = "IT",
    priority: str = "medium",
    database_url: str | None = None,
    fallback_path: Path | None = None,
) -> dict[str, Any]:
    """Create a support ticket in Postgres, falling back to a local JSON log if DB is unavailable."""
    settings = get_settings()
    requester = (requester_employee_id or "UNKNOWN").strip().upper()
    norm_category = category.strip().upper() if category else "IT"
    if norm_category not in _VALID_CATEGORIES:
        norm_category = "OTHER"

    norm_priority = priority.strip().lower() if priority else "medium"
    if norm_priority not in _VALID_PRIORITIES:
        norm_priority = "medium"

    date_part = datetime.now(timezone.utc).strftime("%Y%m%d")
    ticket_id = f"TKT-{date_part}-{uuid.uuid4().hex[:6].upper()}"
    created_at = datetime.now(timezone.utc).isoformat()

    record = {
        "ticket_id": ticket_id,
        "requester_employee_id": requester,
        "category": norm_category,
        "priority": norm_priority,
        "summary": summary.strip(),
        "description": description.strip(),
        "status": "open",
        "created_at": created_at,
    }

    dsn = database_url if database_url is not None else settings.database_url
    if dsn:
        try:
            with psycopg.connect(dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO tickets (
                            ticket_id, requester_employee_id, category, priority,
                            summary, description, status
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            ticket_id,
                            requester,
                            norm_category,
                            norm_priority,
                            record["summary"],
                            record["description"],
                            "open",
                        ),
                    )
                conn.commit()
            return {"storage": "postgres", **record}
        except psycopg.Error as exc:
            logger.warning("Postgres unavailable for create_ticket (%s); using JSON fallback.", exc)

    target_json = fallback_path or (settings.data_dir / "tickets_fallback.json")
    target_json.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if target_json.exists():
        try:
            existing = json.loads(target_json.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            existing = []
    existing.append(record)
    target_json.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return {"storage": "json_fallback", **record}
