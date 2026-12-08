"""L1 Deterministic Engine (v2): Standard JSON-RPC 2.0 MCP Server + Multi-Fact Anti-Fanout & Time-Intelligence.

Upgrades:
  - Uses `MCPServerRegistry` (`tools/list` + `tools/call` + recursive JSON Schema validation).
  - Supports Multi-Fact Star-Schema queries (`corp_acct_dep_bal` + `corp_contract_loan_bal`)
    compiled into Symmetric Pre-Aggregated Multi-CTEs (zero 1:N*1:M fan-out!).
  - Supports Period-over-Period CTEs (`MOM`, `YOY`, `YTD`) and Window Functions (`ROLLING_7D`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from app.data.mock_warehouse import WarehouseExecutor
from app.mcp.protocol import MCPServerRegistry, MCPToolDefinition
from app.models import ChartSpec, GroundedQuery, UserContext
from app.observability.token_tracker import RequestTokenTracker
from app.security.sql_guard import GuardResult, SQLSecurityGuard
from app.semantic.compiler import SemanticSQLCompiler
from app.semantic.hub import HybridRetriever, SemanticHub


@dataclass
class L1ExecutionOutput:
    answer: str
    rows: List[Dict[str, Any]]
    chart: ChartSpec
    raw_sqls: List[str]
    safe_sqls: List[str]
    tool_trace: List[Dict[str, Any]]
    is_multi_cte: bool
    masked_columns: List[str]
    deferred_unloaded_tools: int = 0


class L1SemanticAPIEngine:
    """Executes deterministic L1 financial queries through an MCP-compliant Tool Server."""

    def __init__(
        self,
        hub: SemanticHub,
        compiler: SemanticSQLCompiler,
        guard: SQLSecurityGuard,
        executor: WarehouseExecutor,
    ):
        self.hub = hub
        self.compiler = compiler
        self.guard = guard
        self.executor = executor
        self.mcp_server = MCPServerRegistry()
        self._register_mcp_tools()
        self.tool_retriever = HybridRetriever(
            [
                (t.name, f"{t.name} {t.description} {' '.join(t.tags)}", t)
                for t in self.mcp_server.tools.values()
            ]
        )

    @property
    def tools(self) -> Dict[str, MCPToolDefinition]:
        return self.mcp_server.tools

    def _exec_dsl_handler(self, arguments: Dict[str, Any], user: UserContext) -> Dict[str, Any]:
        raw_sql = self.compiler.compile_metric_dsl(arguments)
        guard_res: GuardResult = self.guard.validate_and_rewrite(raw_sql, user)
        rows = self.executor.execute_select(guard_res.safe_sql)
        return {
            "raw_sql": raw_sql,
            "safe_sql": guard_res.safe_sql,
            "parser_backend": guard_res.parser_backend,
            "masked_columns": guard_res.masked_columns,
            "rows": rows,
        }

    def _register_mcp_tools(self) -> None:
        common_schema = {
            "type": "object",
            "properties": {
                "metrics": {
                    "type": "array",
                    "minItems": 1,
                    "items": {"type": "string", "enum": list(self.hub.metrics.keys())},
                },
                "dimensions": {"type": "array", "items": {"type": "string"}},
                "org_ids": {"type": "array", "items": {"type": "string"}},
                "biz_date": {"type": "string"},
                "compare_date": {"type": "string"},
                "time_comparison": {
                    "type": "string",
                    "enum": ["NONE", "MOM", "YOY", "YTD", "ROLLING_7D"],
                },
                "business_line": {"type": "string", "enum": ["CORP", "RETAIL"]},
                "deposit_scope": {"type": "string", "enum": ["GENERAL", "WITH_INTERBANK"]},
                "currency": {"type": "string", "enum": ["CNY", "USD_EQ_CNY"]},
                "limit": {"type": "integer", "minimum": 1, "maximum": 500},
                "sort_order": {"type": "string", "enum": ["DESC", "ASC"]},
            },
            "required": ["metrics", "biz_date"],
            "additionalProperties": False,
        }

        self.mcp_server.register_tool(
            MCPToolDefinition(
                name="query_financial_metrics_dsl",
                description="通用金融语义指标查询MCP工具：支持单表、多事实表防Fan-out聚合及同比/环比/较年初/7日滚动窗口编译。",
                input_schema=common_schema,
                handler=self._exec_dsl_handler,
                tags=["存款", "贷款", "AUM", "同比", "环比", "较年初", "滚动", "行业", "多表"],
            )
        )
        self.mcp_server.register_tool(
            MCPToolDefinition(
                name="query_npl_regulatory_metrics",
                description="监管风控指标MCP工具：精确计算不良贷款率、拨备覆盖率、不良余额（强制先聚合再相除）。",
                input_schema=common_schema,
                handler=self._exec_dsl_handler,
                tags=["不良率", "不良贷款", "拨备覆盖率", "NPL", "风控", "监管"],
            )
        )
        self.mcp_server.register_tool(
            MCPToolDefinition(
                name="query_deposit_branch_ranking",
                description="分支行存款绩效排行榜MCP工具：支持对公/零售存款时点与月日均余额TopN排名。",
                input_schema=common_schema,
                handler=self._exec_dsl_handler,
                tags=["存款", "排名", "Top", "前几名", "支行", "分行", "日均余额"],
            )
        )
        self.mcp_server.register_tool(
            MCPToolDefinition(
                name="query_multi_fact_corporate_mcp",
                description="对公星型多事实表防扇出MCP工具：按行业、评级、企业规模联合查询对公账户存款、合同贷款与利息收支。",
                input_schema=common_schema,
                handler=self._exec_dsl_handler,
                tags=["对公账户", "合同贷款", "行业", "信用评级", "企业规模", "利息收入", "加权利率"],
            )
        )
        self.mcp_server.register_tool(
            MCPToolDefinition(
                name="query_time_intelligence_mcp",
                description="时间智能对比MCP工具：自动编译跨年同比YoY、上期环比MoM、较年初增量YTD与7日滚动窗口指标。",
                input_schema=common_schema,
                handler=self._exec_dsl_handler,
                tags=["同比", "环比", "较年初", "7日滚动", "移动平均", "YoY", "MoM", "YTD"],
            )
        )
        self.mcp_server.register_tool(
            MCPToolDefinition(
                name="query_wealth_aum_overview_mcp",
                description="零售财富管理AUM总览MCP工具：按分支行查询零售AUM期末规模与达标情况。",
                input_schema=common_schema,
                handler=self._exec_dsl_handler,
                tags=["零售AUM", "财富", "客户总资产", "私行", "AUM"],
            )
        )

    def retrieve_and_select_tool(
        self, grounded: GroundedQuery, token_tracker: Optional[RequestTokenTracker] = None
    ) -> Tuple[str, Dict[str, Any], int]:
        # Stage 1: Deferred Tool Loading - hydrate ONLY Top-2 candidate tool JSON Schemas!
        candidates = self.tool_retriever.search(grounded.raw_query, top_k=2)
        candidate_names = [cid for cid, _, _ in candidates] or ["query_financial_metrics_dsl"]

        if any(m in ("npl_ratio", "provision_coverage_ratio", "npl_bal_eod") for m in grounded.metrics):
            tool_name = "query_npl_regulatory_metrics"
        elif any(
            m in ("corp_acct_dep_bal", "corp_contract_loan_bal", "corp_loan_interest_income", "corp_dep_interest_cost", "corp_loan_weighted_rate")
            for m in grounded.metrics
        ):
            tool_name = "query_multi_fact_corporate_mcp"
        elif grounded.time_comparison != "NONE":
            tool_name = "query_time_intelligence_mcp"
        elif grounded.top_n and any(m in ("deposit_bal_eod", "deposit_bal_mavg") for m in grounded.metrics):
            tool_name = "query_deposit_branch_ranking"
        elif "retail_aum_eod" in grounded.metrics:
            tool_name = "query_wealth_aum_overview_mcp"
        else:
            tool_name = "query_financial_metrics_dsl"

        hydrated_names = list(dict.fromkeys([tool_name] + candidate_names))[:2]
        hydrated_json, saved_schema_chars = self.mcp_server.deferred_load_schemas(hydrated_names)
        unloaded_count = max(0, len(self.mcp_server.tools) - len(hydrated_names))

        dsl_args: Dict[str, Any] = {
            "metrics": grounded.metrics,
            "dimensions": grounded.dimensions,
            "org_ids": grounded.org_ids,
            "biz_date": grounded.end_date or "2026-12-07",
            "time_comparison": grounded.time_comparison,
            "deposit_scope": grounded.deposit_scope or "GENERAL",
            "currency": grounded.currency,
            "limit": grounded.top_n or 50,
            "sort_order": grounded.sort_order,
        }
        if grounded.compare_end_date:
            dsl_args["compare_date"] = grounded.compare_end_date
        if grounded.business_line in ("CORP", "RETAIL"):
            dsl_args["business_line"] = grounded.business_line

        if token_tracker:
            token_tracker.add_saved_chars("deferred_mcp", saved_schema_chars)
            token_tracker.record_llm_call(
                stage="l1_mcp_slot_filling",
                model_tier="small",
                prompt_text=f"Query: {grounded.raw_query}\nHydratedTools: {hydrated_json}",
                completion_text=f'{{"tool": "{tool_name}", "args": {dsl_args}}}',
            )
        return tool_name, dsl_args, unloaded_count

    def execute(
        self,
        grounded: GroundedQuery,
        user: UserContext,
        token_tracker: Optional[RequestTokenTracker] = None,
    ) -> L1ExecutionOutput:
        tool_name, dsl_args, unloaded_tools = self.retrieve_and_select_tool(
            grounded, token_tracker=token_tracker
        )
        # Dispatch strictly through JSON-RPC 2.0 MCP Server (runs recursive JSON Schema validation!)
        mcp_out = self.mcp_server.call_tool_strict(tool_name, dsl_args, context=user)

        rows: List[Dict[str, Any]] = mcp_out["rows"]
        raw_sql: str = mcp_out["raw_sql"]
        safe_sql: str = mcp_out["safe_sql"]
        tables_involved = {self.hub.metrics[m].table for m in grounded.metrics if m in self.hub.metrics}
        is_multi_cte = len(tables_involved) >= 2 or raw_sql.upper().startswith("WITH CTE_DIM_DOMAIN")

        answer = self._format_answer(grounded, rows, is_multi_cte)
        chart = self._build_chart(grounded, rows)
        tool_trace = [
            {
                "protocol": "MCP-JSONRPC-2.0",
                "tool": tool_name,
                "deferred_unloaded_tools": unloaded_tools,
                "arguments": dsl_args,
                "multi_fact_anti_fanout": is_multi_cte,
                "time_comparison": grounded.time_comparison,
                "parser_backend": mcp_out["parser_backend"],
            }
        ]
        return L1ExecutionOutput(
            answer=answer,
            rows=rows,
            chart=chart,
            raw_sqls=[raw_sql],
            safe_sqls=[safe_sql],
            tool_trace=tool_trace,
            is_multi_cte=is_multi_cte,
            masked_columns=mcp_out["masked_columns"],
            deferred_unloaded_tools=unloaded_tools,
        )

    def _format_answer(
        self, grounded: GroundedQuery, rows: List[Dict[str, Any]], is_multi_cte: bool
    ) -> str:
        if not rows:
            return (
                f"在您当前的机构权限范围内，未查询到 {grounded.time_label} "
                f"{'、'.join(grounded.org_names) or '授权机构'} 的相关指标数据。"
            )

        badge = "【多表防扇出语义口径·Multi-CTE】" if is_multi_cte else "【官方标准口径】"
        metric_names = [self.hub.metrics[m].display_name for m in grounded.metrics if m in self.hub.metrics]
        tc_map = {"MOM": "环比对比", "YOY": "同比对比", "YTD": "较年初增量", "ROLLING_7D": "7日滚动均值"}
        tc_suffix = f" · {tc_map[grounded.time_comparison]}" if grounded.time_comparison in tc_map else ""
        line_label = {"CORP": "对公", "RETAIL": "零售"}.get(grounded.business_line or "", "全条线")
        header = (
            f"{badge}{grounded.time_label} · {'/'.join(grounded.org_names) or '授权机构汇总'} · "
            f"{line_label} · {'、'.join(metric_names)}{tc_suffix}"
        )

        # Format Period-over-Period comparison (MoM / YoY / YTD)
        if grounded.time_comparison in ("MOM", "YOY", "YTD") and rows:
            mode_l = grounded.time_comparison.lower()
            m0 = grounded.metrics[0]
            mdef = self.hub.metrics[m0]
            if not grounded.dimensions and len(rows) == 1:
                r = rows[0]
                curr_v = r.get(m0, 0.0)
                prev_v = r.get(f"prev_{m0}", 0.0)
                diff_v = r.get(f"{mode_l}_diff", 0.0)
                pct_v = r.get(f"{mode_l}_pct", 0.0)
                return (
                    f"{header}\n"
                    f"当期值：**{curr_v:,.2f} {mdef.unit}**；基期值：{prev_v:,.2f} {mdef.unit}；"
                    f"变动额：**{diff_v:+,.2f} {mdef.unit}**（增幅 **{pct_v:+.2f}%**）。"
                )

        # Format Rolling 7D Window
        if grounded.time_comparison == "ROLLING_7D":
            m0 = grounded.metrics[0]
            mdef = self.hub.metrics[m0]
            lines = [f"{header}（最近 {len(rows)} 日窗口明细）："]
            for r in rows[:7]:
                lines.append(
                    f"  - {r['biz_date']}：当日值 {r[m0]:,.2f} {mdef.unit} | 7日滚动均值 **{r['rolling_7d_avg']:,.2f} {mdef.unit}**"
                )
            return "\n".join(lines)

        if not grounded.dimensions and len(rows) == 1:
            parts = []
            for m in grounded.metrics:
                mdef = self.hub.metrics[m]
                val = rows[0].get(m)
                if mdef.unit == "%":
                    val_str = f"{val:.4f}%" if m in ("npl_ratio", "corp_loan_weighted_rate") else f"{val:.2f}%"
                else:
                    val_str = f"{val:,.2f} {mdef.unit}" if isinstance(val, (int, float)) else str(val)
                parts.append(f"{mdef.display_name}：**{val_str}**")
            return f"{header}\n" + "；".join(parts) + "。"

        dim = grounded.dimensions[0] if grounded.dimensions else list(rows[0].keys())[0]
        lines = [f"{header}（共返回 {len(rows)} 条记录）："]
        for idx, row in enumerate(rows[:10], 1):
            metric_strs = []
            for m in grounded.metrics:
                if m in row:
                    md = self.hub.metrics[m]
                    v = row[m]
                    v_fmt = f"{v:.4f}%" if md.unit == "%" else f"{v:,.2f} {md.unit}"
                    metric_strs.append(f"{md.display_name}={v_fmt}")
            for extra_col in ("mom_pct", "yoy_pct", "ytd_pct"):
                if extra_col in row and row[extra_col] is not None:
                    metric_strs.append(f"增幅={row[extra_col]:+.2f}%")
            lines.append(f"  {idx}. {row.get(dim)}：{'，'.join(metric_strs)}")
        return "\n".join(lines)

    def _build_chart(self, grounded: GroundedQuery, rows: List[Dict[str, Any]]) -> ChartSpec:
        title = f"{grounded.time_label} {'/'.join(self.hub.metrics[m].display_name for m in grounded.metrics)}"
        if grounded.time_comparison == "ROLLING_7D":
            return ChartSpec(
                chart_type="line",
                title=title + " (7日滚动均值)",
                x_field="biz_date",
                y_fields=[grounded.metrics[0], "rolling_7d_avg"],
                series_data=list(reversed(rows)),
            )
        if not grounded.dimensions:
            return ChartSpec(
                chart_type="kpi",
                title=title,
                y_fields=grounded.metrics,
                series_data=rows,
            )
        return ChartSpec(
            chart_type="bar",
            title=title,
            x_field=grounded.dimensions[0],
            y_fields=grounded.metrics,
            series_data=rows,
        )
