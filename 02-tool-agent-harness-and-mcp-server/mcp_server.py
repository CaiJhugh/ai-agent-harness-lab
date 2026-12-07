#!/usr/bin/env python3
"""
Zero-Dependency Standard MCP Server (JSON-RPC 2.0 over stdio)
-------------------------------------------------------------
Exposes Hugh's 3 real production read-only tools as a universal MCP Server
compatible with Cursor, Claude Code, Antigravity, and any MCP client:
  1. check_cloud_servers -> Live Tencent Cloud 43.139.10.174 health check
  2. read_agent_memory   -> Project 03 SQLite compacted snapshot & items
  3. query_finance_kg    -> Project 04 2-hop Finance Compliance Knowledge Graph

Protocol rule:
  - stdout is strictly reserved for newline-delimited JSON-RPC 2.0 responses.
  - All logs (if any) MUST go to stderr so the MCP transport stays clean.
"""

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from agent_harness import (  # noqa: E402
    tool_check_cloud_servers,
    tool_query_finance_kg,
    tool_read_agent_memory,
)

MCP_TOOLS = [
    {
        "name": "check_cloud_servers",
        "description": "实时检查蔡佳洪腾讯云 43.139.10.174 上 1 号金融合规 RAG 与 2 号 B2B 出海引擎的公网在线健康度与延迟。",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "read_agent_memory",
        "description": "读取 3 号常驻 Agent 的 SQLite 长期记忆压缩快照（memory_snapshots）与最近记录的 AI 情报条目（seen_items）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "返回最近多少条明细，默认 5（上限 10）"},
            },
            "required": [],
        },
    },
    {
        "name": "query_finance_kg",
        "description": "通过 2 跳知识图谱查询券商金融合规红线、账户分级费率、支付宝渠道例外与两融/科创板/逆回购开通门槛。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "需要查询的金融业务或合规问题"},
            },
            "required": ["question"],
        },
    },
]

TOOL_HANDLERS = {
    "check_cloud_servers": lambda args: tool_check_cloud_servers(),
    "read_agent_memory": lambda args: tool_read_agent_memory(args.get("limit", 5)),
    "query_finance_kg": lambda args: tool_query_finance_kg(args.get("question", "")),
}


def send_response(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def handle_request(req: dict) -> None:
    method = req.get("method", "")
    req_id = req.get("id")
    params = req.get("params") or {}

    # JSON-RPC notifications have no `id` and MUST NOT receive a response.
    if req_id is None:
        return

    if method == "initialize":
        client_version = params.get("protocolVersion") or "2024-11-05"
        send_response(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": client_version,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "hugh-ops-mcp", "version": "1.0.0"},
                },
            }
        )
        return

    if method == "ping":
        send_response({"jsonrpc": "2.0", "id": req_id, "result": {}})
        return

    if method == "tools/list":
        send_response({"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}})
        return

    if method == "tools/call":
        tool_name = params.get("name", "")
        tool_args = params.get("arguments") or {}
        if tool_name not in TOOL_HANDLERS:
            send_response(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Unknown tool: {tool_name}"}],
                        "isError": True,
                    },
                }
            )
            return
        try:
            output = TOOL_HANDLERS[tool_name](tool_args)
            send_response(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(output, ensure_ascii=False, indent=2)}],
                        "isError": False,
                    },
                }
            )
        except Exception as exc:
            send_response(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Tool execution error: {exc}"}],
                        "isError": True,
                    },
                }
            )
        return

    send_response(
        {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    )


def main() -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        handle_request(req)


if __name__ == "__main__":
    main()
