"""Scoped Postgres lookup tools exposed by the custom MCP server."""

from typing import Any

import psycopg
from psycopg.rows import dict_row

from app.config import get_settings
from app.guardrails import log_guardrail_event


def _normalize_employee_id(value: str | None) -> str:
    """Normalize employee ID strings (e.g., ' e102 ' -> 'E102')."""
    return (value or "").strip().upper()


def _check_authorization(target_id: str, requester_id: str) -> dict[str, Any] | None:
    """Enforce per-employee scoping: a requester can only query their own record."""
    if not requester_id:
        log_guardrail_event(
            layer="mcp_authorization",
            decision="denied",
            reason="Missing requester_employee_id",
            requester_employee_id="missing",
            input_preview=f"target={target_id}",
        )
        return {
            "status": "denied",
            "error": "MISSING_REQUESTER_ID",
            "message": "Authentication required: requester_employee_id was not provided.",
        }

    if target_id != requester_id:
        log_guardrail_event(
            layer="mcp_authorization",
            decision="denied",
            reason=f"Cross-employee lookup denied: {requester_id} requested {target_id}",
            requester_employee_id=requester_id,
            input_preview=f"target={target_id}",
        )
        return {
            "status": "denied",
            "error": "AUTHORIZATION_DENIED",
            "message": (
                f"Access denied: requester {requester_id} is not authorized to view records "
                f"for {target_id}. Self-service lookups are strictly scoped to your own "
                "employee ID. For team leave history or compensation inquiries, please use "
                "the HRIS Manager Portal or submit an HR escalation ticket."
            ),
        }
    return None


def get_employee_leave_balance(
    employee_id: str,
    requester_employee_id: str,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Return leave balance for employee_id if and only if requester_employee_id matches."""
    requester_norm = _normalize_employee_id(requester_employee_id)
    target_norm = _normalize_employee_id(employee_id)
    if target_norm in ("", "ME", "SELF"):
        target_norm = requester_norm

    denied = _check_authorization(target_norm, requester_norm)
    if denied is not None:
        return denied

    dsn = database_url or get_settings().database_url
    try:
        with psycopg.connect(dsn, row_factory=dict_row) as conn:
            with conn.cursor() as cur:
                # Explicitly exclude salary_inr, email, and phone at query level
                cur.execute(
                    """
                    SELECT employee_id, name, department, role,
                           leave_balance, annual_leave_entitlement
                    FROM employees
                    WHERE employee_id = %s
                    """,
                    (target_norm,),
                )
                row = cur.fetchone()
    except psycopg.Error as exc:
        return {
            "status": "error",
            "error": "DATABASE_ERROR",
            "message": f"Unable to query employee database: {exc}",
        }

    if not row:
        return {
            "status": "not_found",
            "error": "EMPLOYEE_NOT_FOUND",
            "message": f"No employee record found for {target_norm}.",
        }

    return {
        "status": "ok",
        "employee_id": row["employee_id"],
        "name": row["name"],
        "department": row["department"],
        "role": row["role"],
        "leave_balance": row["leave_balance"],
        "annual_leave_entitlement": row["annual_leave_entitlement"],
    }


def get_my_profile(
    requester_employee_id: str,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Return safe non-sensitive profile metadata for the authenticated requester."""
    requester_norm = _normalize_employee_id(requester_employee_id)
    if not requester_norm:
        return {
            "status": "denied",
            "error": "MISSING_REQUESTER_ID",
            "message": "Authentication required: requester_employee_id was not provided.",
        }

    dsn = database_url or get_settings().database_url
    try:
        with psycopg.connect(dsn, row_factory=dict_row) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT employee_id, name, department, role,
                           leave_balance, annual_leave_entitlement, manager_id
                    FROM employees
                    WHERE employee_id = %s
                    """,
                    (requester_norm,),
                )
                row = cur.fetchone()
    except psycopg.Error as exc:
        return {
            "status": "error",
            "error": "DATABASE_ERROR",
            "message": f"Unable to query employee database: {exc}",
        }

    if not row:
        return {
            "status": "not_found",
            "error": "EMPLOYEE_NOT_FOUND",
            "message": f"No employee record found for {requester_norm}.",
        }

    return {"status": "ok", **dict(row)}


def get_my_tickets(
    requester_employee_id: str,
    limit: int = 10,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Return support tickets created by the authenticated requester (strictly scoped)."""
    requester_norm = _normalize_employee_id(requester_employee_id)
    if not requester_norm:
        log_guardrail_event(
            layer="mcp_authorization",
            decision="denied",
            reason="Missing requester_employee_id for get_my_tickets",
            requester_employee_id="missing",
            input_preview="tickets",
        )
        return {
            "status": "denied",
            "error": "MISSING_REQUESTER_ID",
            "message": "Authentication required: requester_employee_id was not provided.",
        }

    safe_limit = max(1, min(int(limit), 25))
    dsn = database_url or get_settings().database_url
    try:
        with psycopg.connect(dsn, row_factory=dict_row) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT ticket_id, category, priority, summary, status, created_at
                    FROM tickets
                    WHERE requester_employee_id = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (requester_norm, safe_limit),
                )
                rows = cur.fetchall()
    except psycopg.Error as exc:
        return {
            "status": "error",
            "error": "DATABASE_ERROR",
            "message": f"Unable to query tickets database: {exc}",
        }

    tickets = []
    for row in rows:
        item = dict(row)
        if item.get("created_at") is not None:
            item["created_at"] = item["created_at"].isoformat()
        tickets.append(item)

    return {
        "status": "ok",
        "requester_employee_id": requester_norm,
        "count": len(tickets),
        "tickets": tickets,
    }


def close_my_ticket(
    ticket_id: str,
    requester_employee_id: str,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Close a support ticket if and only if it belongs to requester_employee_id."""
    requester_norm = _normalize_employee_id(requester_employee_id)
    ticket_norm = (ticket_id or "").strip().upper()
    if not requester_norm:
        log_guardrail_event(
            layer="mcp_authorization",
            decision="denied",
            reason="Missing requester_employee_id for close_my_ticket",
            requester_employee_id="missing",
            input_preview=f"ticket={ticket_norm}",
        )
        return {
            "status": "denied",
            "error": "MISSING_REQUESTER_ID",
            "message": "Authentication required: requester_employee_id was not provided.",
        }
    if not ticket_norm:
        return {
            "status": "error",
            "error": "MISSING_TICKET_ID",
            "message": "A valid ticket_id (e.g., TKT-...) is required.",
        }

    dsn = database_url or get_settings().database_url
    try:
        with psycopg.connect(dsn, row_factory=dict_row) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT ticket_id, requester_employee_id, status
                    FROM tickets
                    WHERE ticket_id = %s
                    """,
                    (ticket_norm,),
                )
                row = cur.fetchone()
                if not row:
                    return {
                        "status": "not_found",
                        "error": "TICKET_NOT_FOUND",
                        "message": f"No ticket found with ID {ticket_norm}.",
                    }
                owner = _normalize_employee_id(row["requester_employee_id"])
                if owner != requester_norm:
                    log_guardrail_event(
                        layer="mcp_authorization",
                        decision="denied",
                        reason=f"Cross-employee ticket close denied: {requester_norm} tried to close {ticket_norm}",
                        requester_employee_id=requester_norm,
                        input_preview=f"ticket={ticket_norm}",
                    )
                    return {
                        "status": "denied",
                        "error": "AUTHORIZATION_DENIED",
                        "message": f"Access denied: requester {requester_norm} can only close their own tickets.",
                    }
                if row["status"] == "closed":
                    return {
                        "status": "ok",
                        "ticket_id": ticket_norm,
                        "ticket_status": "closed",
                        "message": f"Ticket {ticket_norm} is already closed.",
                    }
                cur.execute(
                    """
                    UPDATE tickets
                    SET status = 'closed'
                    WHERE ticket_id = %s AND requester_employee_id = %s
                    """,
                    (ticket_norm, requester_norm),
                )
            conn.commit()
    except psycopg.Error as exc:
        return {
            "status": "error",
            "error": "DATABASE_ERROR",
            "message": f"Unable to update ticket status: {exc}",
        }

    return {
        "status": "ok",
        "ticket_id": ticket_norm,
        "ticket_status": "closed",
        "message": f"Ticket {ticket_norm} has been closed.",
    }
