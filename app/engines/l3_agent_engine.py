"""L3 Deep Analysis Engine (v2): Dynamic StateGraph Agent + Parallel Fetch + Financial Sandbox + Critic Loop.

Upgrades over v1 linear script:
  1. True Cyclic StateGraph Orchestration (`StateGraph`):
     `planner` -> `parallel_fetcher` (concurrent ThreadPoolExecutor over governed queries)
     -> `sandbox_analyzer` (isolated subprocess running Adtributor / LMDI / Z-Score)
     -> `report_drafter` -> `fact_check_critic`
     -> Conditional Edge: if Fact-Check detects ANY ungrounded number, automatically loops
        back to `report_drafter` with `critic_feedback` (bounded to <= 2 repair cycles)!
  2. Multi-Algorithm Quantitative Sandbox:
     - `ADTRIBUTOR`: Explanatory Power + Jensen-Shannon Divergence root-cause ranking
     - `LMDI_VOLUME_RATE`: Zero-residual Volume-vs-Rate interest income decomposition
     - `TIMESERIES_ANOMALY`: Rolling local-median Z-Score + IQR anomaly spike detection
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

from app.config import settings
from app.data.mock_warehouse import WarehouseExecutor
from app.engines.llm_client import LLMClient
from app.engines.ptc_engine import PTCDynamicEngine
from app.engines.state_graph import END, StateGraph
from app.models import ChartSpec, GroundedQuery, UserContext
from app.observability.token_tracker import RequestTokenTracker
from app.security.sql_guard import SQLSecurityGuard


SANDBOX_RUNNER_SCRIPT = """
import json, sys
sys.path.insert(0, sys.argv[1])
from app.analytics.financial_algorithms import (
    adtributor_attribution,
    lmdi_volume_rate_decomposition,
    detect_timeseries_anomalies,
)

payload = json.loads(sys.stdin.read())
method = payload["method"]
if method == "LMDI_VOLUME_RATE":
    out = lmdi_volume_rate_decomposition(payload["rows"], payload["prev_month"], payload["curr_month"])
elif method == "TIMESERIES_ANOMALY":
    out = detect_timeseries_anomalies(payload["rows"])
else:
    out = adtributor_attribution(payload["rows"], payload["prev_month"], payload["curr_month"])

print(json.dumps(out, ensure_ascii=False))
"""


class NumericFactChecker:
    """Verifies that every numeric figure in generated prose is grounded in the sandbox ResultSet."""

    @staticmethod
    def _collect_allowed_numbers(obj: Any) -> List[float]:
        nums: List[float] = []
        if isinstance(obj, bool):
            return nums
        if isinstance(obj, (int, float)):
            nums.append(float(obj))
            nums.append(abs(float(obj)))
        elif isinstance(obj, dict):
            for v in obj.values():
                nums.extend(NumericFactChecker._collect_allowed_numbers(v))
        elif isinstance(obj, list):
            for item in obj:
                nums.extend(NumericFactChecker._collect_allowed_numbers(item))
        return nums

    def verify(self, text: str, sandbox_result: Dict[str, Any]) -> Tuple[bool, List[str]]:
        allowed = self._collect_allowed_numbers(sandbox_result)
        extracted = re.findall(
            r"([+-]?\d[\d,]*(?:\.\d+)?)\s*(?:万元|%|天|bps|个基点)",
            text,
        )
        # Also verify Z-Score numbers if mentioned
        z_matches = re.findall(r"Z-Score\s*(?:达|=|为)?\s*([+-]?\d+(?:\.\d+)?)", text)
        all_nums = extracted + z_matches

        unmatched: List[str] = []
        for raw_num in all_nums:
            val = float(raw_num.replace(",", ""))
            if not any(abs(val - a) <= 0.02 for a in allowed):
                unmatched.append(raw_num)

        if unmatched:
            return False, [
                f"Fact-Check 未通过：文本中数字 {unmatched} 未在沙箱精确计算结果集中找到依据，请严格按沙箱JSON重写！"
            ]
        return True, [
            f"Fact-Check 通过：共核验 {len(all_nums)} 个关键金额/比率/统计量，100% 溯源至 Python 沙箱计算结果。"
        ]


@dataclass
class L3ExecutionOutput:
    answer: str
    rows: List[Dict[str, Any]]
    chart: ChartSpec
    raw_sqls: List[str]
    safe_sqls: List[str]
    tool_trace: List[Dict[str, Any]]
    fact_ok: bool
    fact_notes: List[str]
    is_ptc: bool = False
    offloaded_rows_count: int = 0


class L3DataAgentEngine:
    """Cyclic StateGraph Data Agent + Programmatic Tool Calling (PTC) Dynamic Engine."""

    def __init__(
        self,
        llm: LLMClient,
        guard: SQLSecurityGuard,
        executor: WarehouseExecutor,
    ):
        self.llm = llm
        self.guard = guard
        self.executor = executor
        self.fact_checker = NumericFactChecker()
        self.ptc_engine = PTCDynamicEngine(llm=llm, db_path=executor.db_path, fact_checker=self.fact_checker)
        self.project_root = str(Path(__file__).resolve().parents[2])
        self.graph = self._build_state_graph()

    def _build_state_graph(self):
        sg = StateGraph()
        sg.add_node("planner", self._node_planner)
        sg.add_node("parallel_fetcher", self._node_parallel_fetcher)
        sg.add_node("sandbox_analyzer", self._node_sandbox_analyzer)
        sg.add_node("report_drafter", self._node_report_drafter)
        sg.add_node("fact_check_critic", self._node_fact_check_critic)

        sg.set_entry_point("planner")
        sg.add_edge("planner", "parallel_fetcher")
        sg.add_edge("parallel_fetcher", "sandbox_analyzer")
        sg.add_edge("sandbox_analyzer", "report_drafter")
        sg.add_edge("report_drafter", "fact_check_critic")

        def critic_router(state: Dict[str, Any]) -> str:
            if state.get("empty_data"):
                return END
            if state.get("fact_ok"):
                return END
            if state.get("draft_attempts", 0) >= 2:
                return END
            return "report_drafter"

        sg.add_conditional_edges("fact_check_critic", critic_router)
        return sg.compile()

    # ------------------------------------------------------------------
    # StateGraph Nodes
    # ------------------------------------------------------------------
    def _node_planner(self, state: Dict[str, Any]) -> Dict[str, Any]:
        grounded: GroundedQuery = state["grounded"]
        method = grounded.attribution_method
        org_filter = ""
        if grounded.org_ids:
            branch_ids = [o for o in grounded.org_ids if o.endswith("00") and o != "000000"]
            if branch_ids:
                org_filter = f" AND branch_id IN ({', '.join(repr(b) for b in branch_ids)})"

        sql_tasks: List[Tuple[str, str]] = []
        if method == "LMDI_VOLUME_RATE":
            # Concurrent fetch of 2026-10 and 2026-11 corporate loan contract volume & interest income
            for m in ("2026-10", "2026-11"):
                sql_tasks.append(
                    (
                        f"fetch_loan_lmdi_{m}",
                        "SELECT f.month_id, d.branch_name, f.loan_product, "
                        "ROUND(SUM(f.principal_wan), 2) AS principal_wan, "
                        "ROUND(SUM(f.interest_income_wan), 4) AS interest_income_wan "
                        "FROM fact_corp_loan_contract f "
                        "INNER JOIN dim_corp_customer d ON f.cust_id = d.cust_id "
                        f"WHERE f.month_id = '{m}'{org_filter.replace('branch_id', 'd.branch_id')} "
                        "GROUP BY f.month_id, d.branch_name, f.loan_product",
                    )
                )
        elif method == "TIMESERIES_ANOMALY":
            line_cond = f" AND business_line = '{grounded.business_line}'" if grounded.business_line in ("CORP", "RETAIL") else ""
            metric_col = "retail_aum_eod" if "AUM" in grounded.raw_query.upper() else "deposit_bal_eod"
            sql_tasks.append(
                (
                    "fetch_daily_series_37d",
                    f"SELECT biz_date, ROUND(SUM({metric_col}), 2) AS daily_val "
                    "FROM ads_fin_core_daily "
                    f"WHERE biz_date BETWEEN '2026-11-01' AND '2026-12-07' AND currency = 'CNY'{line_cond}{org_filter} "
                    "GROUP BY biz_date ORDER BY biz_date ASC",
                )
            )
        else:  # ADTRIBUTOR multi-dimensional root-cause
            for m in ("2026-10", "2026-11"):
                sql_tasks.append(
                    (
                        f"fetch_wealth_aum_{m}",
                        "SELECT month_id, branch_name, product_category, cust_tier, "
                        "ROUND(SUM(aum_wan), 2) AS aum_wan "
                        "FROM ads_wealth_aum_monthly "
                        f"WHERE month_id = '{m}'{org_filter} "
                        "GROUP BY month_id, branch_name, product_category, cust_tier",
                    )
                )

        plan_steps = [
            f"1. 动态规划算法={method}，拆解为 {len(sql_tasks)} 个并行受控取数任务",
            "2. 线程池并行通过零信任递归 AST 护栏拉取明细数据",
            f"3. 隔离 Python 子进程沙箱执行 {method} 定量分析",
            "4. 生成结构化金融经营报告并进入 Fact-Check Critic 闭环校验",
        ]
        return {"method": method, "sql_tasks": sql_tasks, "plan_steps": plan_steps}

    def _node_parallel_fetcher(self, state: Dict[str, Any]) -> Dict[str, Any]:
        user: UserContext = state["user"]
        sql_tasks: List[Tuple[str, str]] = state["sql_tasks"]

        def _guard_and_run(task: Tuple[str, str]) -> Tuple[str, str, str, List[Dict[str, Any]]]:
            tname, raw_sql = task
            gres = self.guard.validate_and_rewrite(raw_sql, user)
            rows = self.executor.execute_select(gres.safe_sql)
            return tname, raw_sql, gres.safe_sql, rows

        raw_sqls: List[str] = []
        safe_sqls: List[str] = []
        merged_rows: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=min(len(sql_tasks), 4)) as pool:
            for _, r_sql, s_sql, part_rows in pool.map(_guard_and_run, sql_tasks):
                raw_sqls.append(r_sql)
                safe_sqls.append(s_sql)
                merged_rows.extend(part_rows)

        return {"raw_sqls": raw_sqls, "safe_sqls": safe_sqls, "fetched_rows": merged_rows}

    def _node_sandbox_analyzer(self, state: Dict[str, Any]) -> Dict[str, Any]:
        raw_rows = state["fetched_rows"]
        raw_chars = len(json.dumps(raw_rows, ensure_ascii=False, default=str))
        payload = {
            "method": state["method"],
            "rows": raw_rows,
            "prev_month": "2026-10",
            "curr_month": "2026-11",
        }
        proc = subprocess.run(
            [sys.executable, "-I", "-c", SANDBOX_RUNNER_SCRIPT, self.project_root],
            input=json.dumps(payload, ensure_ascii=False),
            text=True,
            capture_output=True,
            timeout=settings.sandbox_timeout_seconds,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Python sandbox failure: {proc.stderr.strip()}")
        sandbox_out = json.loads(proc.stdout)
        # Do not pass verbose daily series points into LLM prompt context; offload raw rows!
        prompt_digest = {k: v for k, v in sandbox_out.items() if k != "series"}
        digest_chars = len(json.dumps(prompt_digest, ensure_ascii=False, default=str))
        tracker: Optional[RequestTokenTracker] = state.get("token_tracker")
        if tracker and raw_chars > digest_chars:
            tracker.add_saved_chars("ptc_offloading", raw_chars - digest_chars)
        return {
            "sandbox_out": sandbox_out,
            "prompt_digest": prompt_digest,
            "empty_data": bool(sandbox_out.get("empty")),
            "offloaded_rows": len(raw_rows),
        }

    def _node_report_drafter(self, state: Dict[str, Any]) -> Dict[str, Any]:
        attempts = state.get("draft_attempts", 0) + 1
        if state.get("empty_data"):
            return {
                "draft_report": "在您当前的机构权限范围内，未检索到可用于归因分析的数据。",
                "draft_attempts": attempts,
            }

        grounded: GroundedQuery = state["grounded"]
        draft = self.llm.summarize_attribution(
            query=grounded.raw_query,
            method=state["method"],
            sandbox_result=state.get("prompt_digest") or state["sandbox_out"],
            critic_feedback=state.get("critic_feedback"),
            inject_hallucination_once=bool(state.get("inject_hallucination_once")),
            token_tracker=state.get("token_tracker"),
        )
        return {"draft_report": draft, "draft_attempts": attempts}

    def _node_fact_check_critic(self, state: Dict[str, Any]) -> Dict[str, Any]:
        if state.get("empty_data"):
            return {"fact_ok": True, "fact_notes": ["无数据无需核验"]}
        ok, notes = self.fact_checker.verify(state["draft_report"], state["sandbox_out"])
        feedback = notes[0] if not ok else None
        if ok and state.get("draft_attempts", 1) > 1:
            notes.append(f"（Critic 自愈闭环生效：第 1 版草稿存在数值偏差已被打回，第 {state['draft_attempts']} 版重写核验通过）")
        return {"fact_ok": ok, "fact_notes": notes, "critic_feedback": feedback}

    # ------------------------------------------------------------------
    # Public Entry
    # ------------------------------------------------------------------
    def execute(
        self,
        grounded: GroundedQuery,
        user: UserContext,
        inject_hallucination_once: bool = False,
        token_tracker: Optional[RequestTokenTracker] = None,
    ) -> L3ExecutionOutput:
        # Dispatch dynamic composite formulas to PTC (Programmatic Tool Calling) Engine!
        if grounded.attribution_method == "PTC_DYNAMIC":
            ptc_out = self.ptc_engine.execute(grounded, user, token_tracker=token_tracker)
            return L3ExecutionOutput(
                answer=ptc_out.answer,
                rows=ptc_out.rows,
                chart=ptc_out.chart,
                raw_sqls=ptc_out.raw_sqls,
                safe_sqls=ptc_out.safe_sqls,
                tool_trace=ptc_out.tool_trace,
                fact_ok=ptc_out.fact_ok,
                fact_notes=ptc_out.fact_notes,
                is_ptc=True,
                offloaded_rows_count=sum(
                    c.get("fetched_rows", 0)
                    for t in ptc_out.tool_trace
                    for c in t.get("mcp_calls_inside_sandbox", [])
                ),
            )

        final_state = self.graph.invoke(
            {
                "grounded": grounded,
                "user": user,
                "inject_hallucination_once": inject_hallucination_once,
                "token_tracker": token_tracker,
            },
            max_steps=8,
        )

        sandbox_out = final_state["sandbox_out"]
        method = final_state["method"]
        structured_rows, chart = self._format_structured_outputs(method, sandbox_out)
        tool_trace = [
            {"tool": "state_graph_planner", "method": method, "plan": final_state["plan_steps"]},
            {"tool": "parallel_governed_fetcher", "sql_tasks": len(final_state["safe_sqls"]), "rows": len(final_state["fetched_rows"])},
            {"tool": "isolated_python_sandbox", "algorithm": sandbox_out.get("algorithm", method)},
            {"tool": "fact_check_critic_loop", "draft_attempts": final_state["draft_attempts"], "graph_trace": final_state["_graph_trace"]},
        ]

        return L3ExecutionOutput(
            answer=final_state["draft_report"],
            rows=structured_rows,
            chart=chart,
            raw_sqls=final_state["raw_sqls"],
            safe_sqls=final_state["safe_sqls"],
            tool_trace=tool_trace,
            fact_ok=final_state["fact_ok"],
            fact_notes=final_state["fact_notes"],
            is_ptc=False,
            offloaded_rows_count=int(final_state.get("offloaded_rows", 0)),
        )

    @staticmethod
    def _format_structured_outputs(
        method: str, sandbox_out: Dict[str, Any]
    ) -> Tuple[List[Dict[str, Any]], ChartSpec]:
        if sandbox_out.get("empty"):
            return [], ChartSpec(chart_type="table", title="归因分析", series_data=[])

        if method == "LMDI_VOLUME_RATE":
            waterfall_rows = [
                {"factor": "上期利息收入", "impact_wan": sandbox_out["prev_income_wan"]},
                {"factor": "规模扩张效应(Volume)", "impact_wan": sandbox_out["volume_effect_wan"]},
                {"factor": "利率重定价效应(Rate)", "impact_wan": sandbox_out["rate_effect_wan"]},
                {"factor": "当期利息收入", "impact_wan": sandbox_out["curr_income_wan"]},
            ]
            return (
                sandbox_out["segments"],
                ChartSpec(
                    chart_type="waterfall",
                    title="对公贷款利息收入 LMDI 量价分解瀑布图",
                    x_field="factor",
                    y_fields=["impact_wan"],
                    series_data=waterfall_rows,
                ),
            )

        if method == "TIMESERIES_ANOMALY":
            return (
                sandbox_out["anomalies"] or sandbox_out["series"][-7:],
                ChartSpec(
                    chart_type="line",
                    title="日度资金规模时序异动检测 (Rolling Z-Score + IQR)",
                    x_field="biz_date",
                    y_fields=["value_wan", "baseline_wan"],
                    series_data=sandbox_out["series"],
                ),
            )

        structured = [
            {"dimension": "分行", "name": b["branch_name"], **b}
            for b in sandbox_out.get("by_branch", [])
        ] + [
            {"dimension": "产品大类", "name": p["product_category"], **p}
            for p in sandbox_out.get("by_product", [])
        ]
        return (
            structured,
            ChartSpec(
                chart_type="waterfall",
                title=f"零售AUM Adtributor 根因拆解（{sandbox_out['prev_month']} → {sandbox_out['curr_month']}）",
                x_field="product_category",
                y_fields=["diff_wan", "contribution_pct"],
                series_data=sandbox_out.get("by_product", []),
            ),
        )
