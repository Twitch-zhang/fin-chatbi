"""Standalone Cross-Process MCP Stdio Server (JSON-RPC 2.0 over stdin/stdout).

Can be launched by:
  1. Isolated PTC Python sandboxes via `MCPStdioClient`
  2. External MCP hosts (Claude Desktop / Cursor / Antigravity MCP Inspector)

Every tool invocation strictly enforces the caller's SSO `UserContext` via
`SQLSecurityGuard` (Row-Level Security + Dynamic PII Masking + Cost Guard).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.data.mock_warehouse import WarehouseExecutor
from app.engines.l1_api_engine import L1SemanticAPIEngine
from app.models import UserContext
from app.security.sql_guard import SQLSecurityGuard
from app.semantic.compiler import SemanticSQLCompiler
from app.semantic.hub import SemanticHub
from app.semantic.join_graph import SemanticJoinGraph


def main() -> None:
    if len(sys.argv) < 3:
        sys.stderr.write("Usage: stdio_server.py <db_path> <user_context_json>\n")
        sys.exit(2)

    db_path = Path(sys.argv[1])
    user = UserContext(**json.loads(sys.argv[2]))

    hub = SemanticHub()
    compiler = SemanticSQLCompiler(hub, SemanticJoinGraph())
    guard = SQLSecurityGuard(hub)
    executor = WarehouseExecutor(db_path)
    l1 = L1SemanticAPIEngine(hub, compiler, guard, executor)
    mcp_server = l1.mcp_server

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            resp = mcp_server.handle_jsonrpc(req, context=user)
        except Exception as exc:
            resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32603, "message": str(exc)},
            }
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
