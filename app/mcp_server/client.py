"""MCP stdio client helper to invoke the custom helpdesk Postgres MCP server."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.config import BASE_DIR


async def call_mcp_tool_async(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Spawn the custom MCP server over stdio, invoke tool_name, and parse JSON output."""
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp_server.server"],
        cwd=str(BASE_DIR),
        env=os.environ.copy(),
    )

    try:
        async with stdio_client(server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments=arguments)

                for item in result.content:
                    text = getattr(item, "text", None)
                    if text:
                        try:
                            return json.loads(text)
                        except json.JSONDecodeError:
                            return {"status": "ok", "raw": text}
    except Exception as exc:
        return {
            "status": "error",
            "error": "MCP_TRANSPORT_ERROR",
            "message": f"Failed communicating with MCP server: {exc}",
        }

    return {"status": "error", "message": "Empty response from MCP server."}


def call_mcp_tool(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Synchronous wrapper for invoking an MCP tool from LangGraph tool execution."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(call_mcp_tool_async(tool_name=tool_name, arguments=arguments))

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(
            asyncio.run,
            call_mcp_tool_async(tool_name=tool_name, arguments=arguments),
        ).result()
