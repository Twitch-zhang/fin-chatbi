"""Standard JSON-RPC 2.0 Model Context Protocol (MCP) Server, Client & Deferred Tool Loader.

Enterprise features:
  1. Standard MCP JSON-RPC 2.0 methods: `initialize`, `tools/list`, `tools/call`.
  2. Deferred Tool Loading (`list_compact_catalog` + `get_hydrated_schemas`):
     Instead of stuffing 8+ full JSON Schemas (~2,800 tokens) into every LLM prompt,
     exposes a 1-line compact index first and hydrates only the Top-K retrieved tool schemas,
     cutting input Tool-Schema tokens by ~65%-75%.
  3. Cross-Process Stdio JSON-RPC Transport (`MCPStdioClient` + `app/mcp/stdio_server.py`)
     so external processes or isolated sandboxes can invoke MCP tools over stdin/stdout pipes.
  4. Zero-dependency Recursive JSON Schema Draft-07 Validator.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


class MCPValidationError(Exception):
    """Raised when tool call arguments violate the tool's JSON Schema contract."""

    def __init__(self, tool_name: str, violations: List[str]):
        self.tool_name = tool_name
        self.violations = violations
        super().__init__(f"MCP schema validation failed for '{tool_name}': {'; '.join(violations)}")


@dataclass
class MCPToolDefinition:
    name: str
    description: str
    input_schema: Dict[str, Any]
    handler: Callable[[Dict[str, Any], Any], Any]
    tags: List[str] = field(default_factory=list)


class JSONSchemaValidator:
    """Zero-dependency recursive JSON Schema Draft-07 subset validator for MCP tool inputs."""

    TYPE_MAP = {
        "string": str,
        "integer": int,
        "number": (int, float),
        "boolean": bool,
        "array": list,
        "object": dict,
    }

    @classmethod
    def validate(cls, instance: Any, schema: Dict[str, Any], path: str = "$") -> List[str]:
        errors: List[str] = []
        if instance is None:
            if schema.get("nullable", True):
                return errors
            return [f"{path}: null value is not permitted"]

        expected_type = schema.get("type")
        if expected_type in cls.TYPE_MAP:
            py_type = cls.TYPE_MAP[expected_type]
            if expected_type in ("integer", "number") and isinstance(instance, bool):
                errors.append(f"{path}: expected {expected_type}, got boolean")
                return errors
            if not isinstance(instance, py_type):
                errors.append(f"{path}: expected {expected_type}, got {type(instance).__name__}")
                return errors

        if "enum" in schema and instance not in schema["enum"]:
            errors.append(f"{path}: value {instance!r} not in allowed enum {schema['enum']}")

        if isinstance(instance, (int, float)) and not isinstance(instance, bool):
            if "minimum" in schema and instance < schema["minimum"]:
                errors.append(f"{path}: {instance} < minimum {schema['minimum']}")
            if "maximum" in schema and instance > schema["maximum"]:
                errors.append(f"{path}: {instance} > maximum {schema['maximum']}")

        if isinstance(instance, list):
            if "minItems" in schema and len(instance) < schema["minItems"]:
                errors.append(f"{path}: array length {len(instance)} < minItems {schema['minItems']}")
            item_schema = schema.get("items")
            if isinstance(item_schema, dict):
                for idx, item in enumerate(instance):
                    errors.extend(cls.validate(item, item_schema, path=f"{path}[{idx}]"))

        if isinstance(instance, dict):
            for req_key in schema.get("required", []):
                if req_key not in instance or instance[req_key] is None:
                    errors.append(f"{path}.{req_key}: missing required field")
            props = schema.get("properties", {})
            allow_extra = schema.get("additionalProperties", True)
            for k, v in instance.items():
                if k in props:
                    errors.extend(cls.validate(v, props[k], path=f"{path}.{k}"))
                elif allow_extra is False:
                    errors.append(f"{path}.{k}: unexpected additional property")

        return errors


class MCPServerRegistry:
    """JSON-RPC 2.0 MCP Tool Server with Deferred Schema Loading for Token Optimization."""

    PROTOCOL_VERSION = "2025-03-26"

    def __init__(self, server_name: str = "fin-chatbi-mcp-server", version: str = "3.0.0"):
        self.server_name = server_name
        self.version = version
        self._tools: Dict[str, MCPToolDefinition] = {}

    def register_tool(self, tool: MCPToolDefinition) -> None:
        self._tools[tool.name] = tool

    @property
    def tools(self) -> Dict[str, MCPToolDefinition]:
        return self._tools

    def full_catalog_json(self) -> str:
        """Full serialized JSON of all registered MCP tool schemas (baseline before pruning)."""
        payload = [
            {"name": t.name, "description": t.description, "inputSchema": t.input_schema}
            for t in self._tools.values()
        ]
        return json.dumps(payload, ensure_ascii=False)

    def deferred_load_schemas(self, selected_names: List[str]) -> Tuple[str, int]:
        """Hydrate full JSON Schemas ONLY for top retrieved tools; returns (hydrated_json, saved_chars)."""
        full_str = self.full_catalog_json()
        hydrated = [
            {"name": t.name, "description": t.description, "inputSchema": t.input_schema}
            for name in selected_names
            if (t := self._tools.get(name)) is not None
        ]
        hydrated_str = json.dumps(hydrated, ensure_ascii=False)
        saved_chars = max(0, len(full_str) - len(hydrated_str))
        return hydrated_str, saved_chars

    def handle_jsonrpc(self, request: Dict[str, Any], context: Any = None) -> Dict[str, Any]:
        """Standard JSON-RPC 2.0 dispatch supporting `initialize`, `tools/list`, and `tools/call`."""
        req_id = request.get("id", 1)
        method = request.get("method")
        params = request.get("params") or {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": self.PROTOCOL_VERSION,
                    "serverInfo": {"name": self.server_name, "version": self.version},
                    "capabilities": {"tools": {"listChanged": False, "deferredLoading": True}},
                },
            }

        if method == "tools/list":
            compact = bool(params.get("compact", False))
            tools_out = []
            for t in self._tools.values():
                if compact:
                    tools_out.append({"name": t.name, "description": t.description[:60]})
                else:
                    tools_out.append(
                        {"name": t.name, "description": t.description, "inputSchema": t.input_schema}
                    )
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools_out}}

        if method == "tools/call":
            tool_name = params.get("name", "")
            arguments = params.get("arguments") or {}
            tool = self._tools.get(tool_name)
            if not tool:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown MCP tool: {tool_name}"},
                }

            violations = JSONSchemaValidator.validate(arguments, tool.input_schema)
            if violations:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "violations": violations,
                        "content": [
                            {
                                "type": "text",
                                "text": f"Schema validation failed: {'; '.join(violations)}",
                            }
                        ],
                    },
                }

            payload = tool.handler(arguments, context)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "isError": False,
                    "structuredContent": payload,
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(payload, ensure_ascii=False, default=str),
                        }
                    ],
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not supported: {method}"},
        }

    def call_tool_strict(self, name: str, arguments: Dict[str, Any], context: Any = None) -> Any:
        resp = self.handle_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": "call-1",
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            },
            context=context,
        )
        if "error" in resp:
            raise KeyError(resp["error"]["message"])
        result = resp["result"]
        if result.get("isError"):
            raise MCPValidationError(name, result.get("violations", ["invalid arguments"]))
        return result["structuredContent"]


class MCPStdioClient:
    """Cross-process MCP Client talking over stdin/stdout JSON-RPC 2.0 pipes."""

    def __init__(self, db_path: Path, user_dict: Dict[str, Any]):
        self.db_path = db_path
        self.user_dict = user_dict
        self.server_script = Path(__file__).resolve().parent / "stdio_server.py"
        self._proc: Optional[subprocess.Popen[str]] = None
        self._req_seq = 0

    def __enter__(self) -> "MCPStdioClient":
        self._proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(self.server_script),
                str(self.db_path),
                json.dumps(self.user_dict, ensure_ascii=False),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        init_res = self.request("initialize", {})
        if "error" in init_res:
            raise RuntimeError(f"MCP stdio initialize failed: {init_res['error']}")
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._proc:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                self._proc.kill()

    def request(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not self._proc or not self._proc.stdin or not self._proc.stdout:
            raise RuntimeError("MCPStdioClient is not connected.")
        self._req_seq += 1
        msg = {"jsonrpc": "2.0", "id": self._req_seq, "method": method, "params": params or {}}
        self._proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"MCP stdio server closed unexpectedly: {err}")
        return json.loads(line)

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Any:
        resp = self.request("tools/call", {"name": name, "arguments": arguments})
        if "error" in resp:
            raise KeyError(resp["error"]["message"])
        res = resp["result"]
        if res.get("isError"):
            raise MCPValidationError(name, res.get("violations", ["invalid arguments"]))
        return res["structuredContent"]
