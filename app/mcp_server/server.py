"""Custom minimal MCP server exposing scoped Postgres employee tools over stdio."""

import json
import logging
import sys

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # pragma: no cover - mcp 1.x compatibility
    from mcp.server.fastmcp import FastMCP as MCPServer

from app.mcp_server.tools import (
    close_my_ticket as _close_my_ticket,
    get_employee_leave_balance as _query_leave_balance,
    get_my_profile as _query_my_profile,
    get_my_tickets as _query_my_tickets,
)

# Stdio MCP reserves stdout for JSON-RPC frames; log exclusively to stderr.
logging.basicConfig(level=logging.INFO, stream=sys.stderr)

mcp = MCPServer("helpdesk-postgres-mcp")


@mcp.tool()
def get_employee_leave_balance(employee_id: str, requester_employee_id: str) -> str:
    """Look up an employee's remaining paid leave balance, scoped strictly to requester_employee_id."""
    result = _query_leave_balance(
        employee_id=employee_id,
        requester_employee_id=requester_employee_id,
    )
    return json.dumps(result)


@mcp.tool()
def get_my_profile(requester_employee_id: str) -> str:
    """Retrieve the authenticated requester's non-sensitive HR profile (excludes salary and PII)."""
    result = _query_my_profile(requester_employee_id=requester_employee_id)
    return json.dumps(result)


@mcp.tool()
def get_my_tickets(requester_employee_id: str, limit: int = 10) -> str:
    """Retrieve open and historical support tickets submitted by requester_employee_id."""
    result = _query_my_tickets(requester_employee_id=requester_employee_id, limit=limit)
    return json.dumps(result)


@mcp.tool()
def close_my_ticket(ticket_id: str, requester_employee_id: str) -> str:
    """Close a support ticket owned by requester_employee_id (denies cross-employee access)."""
    result = _close_my_ticket(
        ticket_id=ticket_id,
        requester_employee_id=requester_employee_id,
    )
    return json.dumps(result)


if __name__ == "__main__":
    mcp.run(transport="stdio")
