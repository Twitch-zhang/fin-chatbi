"""PTC (Programmatic Tool Calling) Dynamic Calculation Engine + Python AST Guard + Multi-Turn Feedback.

What makes PTC an enterprise game-changer in ChatBI:
  Instead of ping-ponging 5 sequential Function Calls through the LLM context (stuffing thousands
  of raw table rows into prompts and risking LLM arithmetic hallucinations), the LLM generates a
  compact Python orchestration & analysis script that:
    1. Passes `PythonASTSecurityGuard` (blocks `os/sys/subprocess/socket/open/eval/__dunder__`).
    2. Runs in an isolated subprocess talking to our governed `MCPStdioClient` over JSON-RPC 2.0
       (every `call_mcp_tool(...)` inside Python still enforces the user's SSO Row-Level Security!).
    3. Keeps all raw multi-table rows in Pandas memory inside the sandbox, computing correlations,
       medians, loan-to-deposit ratios, composite risk scores, or multi-step filters locally, and
       emits ONLY the final distilled `result` dict back to the LLM!
    4. Multi-Turn Execution Feedback Loop: if dynamic Python code raises an exception (e.g., `KeyError`
       on a column name or `ZeroDivisionError`), captures concise traceback + live DataFrame schema
       hints and feeds them back to the LLM to self-repair across up to 3 iterations!
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from app.config import settings
from app.models import ChartSpec, GroundedQuery, UserContext
from app.observability.token_tracker import RequestTokenTracker


class PTCSecurityError(Exception):
    """Raised when dynamically generated Python violates zero-trust AST sandbox policy."""


ALLOWED_IMPORTS: Set[str] = {"math", "statistics", "json", "pandas", "numpy"}

FORBIDDEN_BUILTINS: Set[str] = {
    "open", "eval", "exec", "compile", "__import__", "getattr", "setattr",
    "delattr", "globals", "locals", "vars", "dir", "input", "breakpoint",
    "exit", "quit", "memoryview", "type",
}


class PythonASTSecurityGuard:
    """Zero-trust static Python AST verifier blocking sandbox escapes, I/O, and dangerous builtins."""

    @staticmethod
    def validate(code: str) -> None:
        try:
            tree = ast.parse(code, mode="exec")
        except SyntaxError as exc:
            raise ValueError(f"Python syntax error at line {exc.lineno}: {exc.msg}") from exc

        assigns_result = False
        for node in ast.walk(tree):
            # 1. Strict module import allowlist
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if root_mod not in ALLOWED_IMPORTS:
                        raise PTCSecurityError(
                            f"Forbidden module import '{alias.name}' blocked by Python AST Guard."
                        )
            elif isinstance(node, ast.ImportFrom):
                root_mod = (node.module or "").split(".")[0]
                if root_mod not in ALLOWED_IMPORTS:
                    raise PTCSecurityError(
                        f"Forbidden from-import '{node.module}' blocked by Python AST Guard."
                    )

            # 2. Block all dunder attribute access (`__class__`, `__subclasses__`, `__globals__`, etc.)
            elif isinstance(node, ast.Attribute):
                if node.attr.startswith("__") or node.attr.endswith("__"):
                    raise PTCSecurityError(
                        f"Dunder attribute access '{node.attr}' blocked to prevent sandbox escape."
                    )

            # 3. Block dangerous builtin calls
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_BUILTINS:
                    raise PTCSecurityError(
                        f"Forbidden builtin call '{node.func.id}()' blocked by Python AST Guard."
                    )

            # 4. Track assignment to output variable `result`
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "result":
                        assigns_result = True

        if not assigns_result:
            raise ValueError("PTC script must assign its distilled output dictionary to variable `result`.")


PTC_SUBPROCESS_HARNESS = """
import json, sys, traceback
from pathlib import Path

project_root = sys.argv[1]
db_path = Path(sys.argv[2])
user_dict = json.loads(sys.argv[3])
sys.path.insert(0, project_root)

from app.mcp.protocol import MCPStdioClient

payload = json.loads(sys.stdin.read())
user_code = payload["code"]

tool_call_logs = []
raw_fetched_chars = 0
last_columns = []

with MCPStdioClient(db_path, user_dict) as mcp_client:
    def call_mcp_tool(tool_name: str, arguments: dict) -> list:
        global raw_fetched_chars, last_columns
        out = mcp_client.call_tool(tool_name, arguments)
        rows = out.get("rows", [])
        raw_str = json.dumps(rows, ensure_ascii=False, default=str)
        raw_fetched_chars += len(raw_str)
        if rows and isinstance(rows[0], dict):
            last_columns = list(rows[0].keys())
        tool_call_logs.append({
            "mcp_tool": tool_name,
            "arguments": arguments,
            "fetched_rows": len(rows),
            "safe_sql": out.get("safe_sql", ""),
            "raw_sql": out.get("raw_sql", ""),
        })
        return rows

    safe_globals = {
        "__builtins__": {
            "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
            "enumerate": enumerate, "filter": filter, "float": float, "int": int,
            "isinstance": isinstance, "len": len, "list": list, "map": map,
            "max": max, "min": min, "pow": pow, "range": range, "reversed": reversed,
            "round": round, "set": set, "sorted": sorted, "str": str, "sum": sum,
            "tuple": tuple, "zip": zip, "__import__": __import__,
            "Exception": Exception, "ValueError": ValueError, "KeyError": KeyError,
            "ZeroDivisionError": ZeroDivisionError,
        },
        "call_mcp_tool": call_mcp_tool,
    }
    local_env = {}
    try:
        exec(user_code, safe_globals, local_env)
        res = local_env.get("result")
        if not isinstance(res, dict):
            raise ValueError("`result` must be a JSON-serializable dict.")
        print(json.dumps({
            "ok": True,
            "result": res,
            "tool_calls": tool_call_logs,
            "raw_fetched_chars": raw_fetched_chars,
        }, ensure_ascii=False, default=str))
    except Exception as exc:
        tb_lines = traceback.format_exc().strip().splitlines()[-4:]
        print(json.dumps({
            "ok": False,
            "error_type": type(exc).__name__,
            "error_msg": str(exc),
            "traceback": "\\n".join(tb_lines),
            "last_mcp_columns": last_columns,
            "tool_calls": tool_call_logs,
        }, ensure_ascii=False))
"""


@dataclass
class PTCExecutionOutput:
    answer: str
    rows: List[Dict[str, Any]]
    chart: ChartSpec
    raw_sqls: List[str]
    safe_sqls: List[str]
    tool_trace: List[Dict[str, Any]]
    fact_ok: bool
    fact_notes: List[str]
    offloaded_saved_chars: int


class PTCDynamicEngine:
    """Programmatic Tool Calling Engine with Python AST Guard & Multi-Turn Execution Feedback."""

    def __init__(self, llm: Any, db_path: Path, fact_checker: Any):
        self.llm = llm
        self.db_path = db_path
        self.fact_checker = fact_checker
        self.ast_guard = PythonASTSecurityGuard()
        self.project_root = str(Path(__file__).resolve().parents[2])
        self.max_ptc_attempts = 3

    def _run_isolated_ptc(
        self, code: str, user: UserContext
    ) -> Dict[str, Any]:
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                PTC_SUBPROCESS_HARNESS,
                self.project_root,
                str(self.db_path),
                json.dumps(user.model_dump(), ensure_ascii=False),
            ],
            input=json.dumps({"code": code}, ensure_ascii=False),
            text=True,
            capture_output=True,
            timeout=settings.sandbox_timeout_seconds + 3,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"PTC subprocess crashed: {proc.stderr.strip()}")
        return json.loads(proc.stdout)

    def execute(
        self,
        grounded: GroundedQuery,
        user: UserContext,
        token_tracker: Optional[RequestTokenTracker] = None,
    ) -> PTCExecutionOutput:
        feedback: Optional[str] = None
        iteration_traces: List[Dict[str, Any]] = []

        for attempt in range(1, self.max_ptc_attempts + 1):
            code = self.llm.generate_ptc_code(
                grounded=grounded,
                previous_feedback=feedback,
                attempt=attempt,
                token_tracker=token_tracker,
            )

            # 1. Zero-Trust Python AST static verification (security violations abort immediately!)
            try:
                self.ast_guard.validate(code)
            except PTCSecurityError:
                raise
            except ValueError as syntax_err:
                feedback = f"AST Syntax/Contract Error: {syntax_err}"
                iteration_traces.append(
                    {"attempt": attempt, "status": "syntax_error", "feedback": feedback}
                )
                if attempt >= self.max_ptc_attempts:
                    raise RuntimeError(f"PTC failed after {attempt} attempts: {feedback}") from syntax_err
                continue

            # 2. Execute inside isolated subprocess talking over MCP Stdio JSON-RPC
            sandbox_resp = self._run_isolated_ptc(code, user)
            if not sandbox_resp.get("ok"):
                cols_hint = sandbox_resp.get("last_mcp_columns") or []
                feedback = (
                    f"Runtime {sandbox_resp.get('error_type')}: {sandbox_resp.get('error_msg')}\n"
                    f"Traceback:\n{sandbox_resp.get('traceback')}\n"
                    f"Available columns from last MCP tool call: {cols_hint}"
                )
                iteration_traces.append(
                    {
                        "attempt": attempt,
                        "status": "runtime_error_feedback",
                        "error_type": sandbox_resp.get("error_type"),
                        "error_msg": sandbox_resp.get("error_msg"),
                        "schema_hint": cols_hint,
                    }
                )
                if attempt >= self.max_ptc_attempts:
                    raise RuntimeError(
                        f"PTC dynamic calculation failed after {attempt} execution feedback turns: {feedback}"
                    )
                continue

            # 3. Success! Distilled result returned while raw rows stayed inside sandbox memory
            distilled: Dict[str, Any] = sandbox_resp["result"]
            mcp_calls: List[Dict[str, Any]] = sandbox_resp.get("tool_calls", [])
            raw_chars = int(sandbox_resp.get("raw_fetched_chars", 0))
            distilled_chars = len(json.dumps(distilled, ensure_ascii=False, default=str))
            offloaded_saved = max(0, raw_chars - distilled_chars)
            if token_tracker:
                token_tracker.add_saved_chars("ptc_offloading", offloaded_saved)

            iteration_traces.append(
                {
                    "attempt": attempt,
                    "status": "success",
                    "self_repaired": attempt > 1,
                    "mcp_stdio_calls": len(mcp_calls),
                    "raw_in_sandbox_chars": raw_chars,
                    "distilled_to_llm_chars": distilled_chars,
                }
            )

            answer = self.llm.summarize_ptc_result(
                grounded.raw_query, distilled, self_repaired=(attempt > 1), token_tracker=token_tracker
            )
            fact_ok, fact_notes = self.fact_checker.verify(answer, distilled)

            rows_out = distilled.get("table_rows") or [
                {k: v for k, v in distilled.items() if not isinstance(v, (list, dict))}
            ]
            raw_sqls = [c["raw_sql"] for c in mcp_calls if c.get("raw_sql")]
            safe_sqls = [c["safe_sql"] for c in mcp_calls if c.get("safe_sql")]

            chart = self._build_chart(grounded, rows_out)
            tool_trace = [
                {
                    "tool": "ptc_programmatic_tool_calling",
                    "transport": "MCP-Stdio-JSONRPC-2.0",
                    "total_attempts": attempt,
                    "self_repaired": attempt > 1,
                    "iterations": iteration_traces,
                    "mcp_calls_inside_sandbox": mcp_calls,
                }
            ]
            return PTCExecutionOutput(
                answer=answer,
                rows=rows_out,
                chart=chart,
                raw_sqls=raw_sqls,
                safe_sqls=safe_sqls,
                tool_trace=tool_trace,
                fact_ok=fact_ok,
                fact_notes=fact_notes,
                offloaded_saved_chars=offloaded_saved,
            )

        raise RuntimeError("Unreachable PTC loop termination.")

    @staticmethod
    def _build_chart(grounded: GroundedQuery, rows: List[Dict[str, Any]]) -> ChartSpec:
        if not rows:
            return ChartSpec(chart_type="table", title="PTC 动态计算结果", series_data=[])
        keys = list(rows[0].keys())
        num_cols = [k for k in keys if isinstance(rows[0].get(k), (int, float))]
        dim_cols = [k for k in keys if k not in num_cols]
        return ChartSpec(
            chart_type="bar" if dim_cols and num_cols else "table",
            title=f"PTC 动态计算：{grounded.raw_query[:26]}",
            x_field=dim_cols[0] if dim_cols else None,
            y_fields=num_cols[:2],
            series_data=rows,
        )
