"""L2 Exploratory Engine (v3): 3-Way RAG + Fine-Grained Column Pruning + Result Offloading + Self-Correction."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from app.config import settings
from app.data.mock_warehouse import WarehouseExecutor
from app.engines.llm_client import LLMClient
from app.models import ChartSpec, GroundedQuery, UserContext
from app.observability.context_cleaner import ContextCleaner
from app.observability.token_tracker import RequestTokenTracker
from app.security.sql_guard import SQLSecurityError, SQLSecurityGuard
from app.semantic.hub import SemanticHub


@dataclass
class L2ExecutionOutput:
    answer: str
    rows: List[Dict[str, Any]]
    chart: ChartSpec
    raw_sqls: List[str]
    safe_sqls: List[str]
    trace_log: List[Dict[str, Any]]
    masked_columns: List[str]
    pruned_columns_count: int = 0
    offloaded_rows_count: int = 0


class L2EnhancedSQLEngine:
    """Handles long-tail exploratory queries with column-level Schema Pruning & Observation Offloading."""

    def __init__(
        self,
        hub: SemanticHub,
        llm: LLMClient,
        guard: SQLSecurityGuard,
        executor: WarehouseExecutor,
    ):
        self.hub = hub
        self.llm = llm
        self.guard = guard
        self.executor = executor

    def _assemble_pruned_3way_rag(
        self,
        query: str,
        allow_pii_masked: bool,
        token_tracker: Optional[RequestTokenTracker] = None,
    ) -> Tuple[str, str, List[str], int]:
        table_hits = self.hub.table_retriever.search(query, top_k=2)
        schema_blocks: List[str] = []
        matched_tables: List[str] = []
        total_pruned_cols = 0

        for tname, _, tmeta in table_hits:
            matched_tables.append(tname)
            kept_cols, pruned_cnt, saved_chars = ContextCleaner.prune_table_columns(
                query=query,
                tmeta=tmeta,
                allow_pii_masked=allow_pii_masked,
                max_relevant_cols=6,
            )
            total_pruned_cols += pruned_cnt
            if token_tracker:
                token_tracker.add_saved_chars("schema_pruning", saved_chars)

            col_lines = "\n".join(f"  - {col}: {desc}" for col, desc in kept_cols.items())
            val_lines = "\n".join(
                f"  - {col} 样例值: {vals}"
                for col, vals in tmeta.sample_values.items()
                if col in kept_cols
            )
            schema_blocks.append(
                f"表名: {tmeta.table_name} ({tmeta.business_name})\n"
                f"剪枝后高相关字段:\n{col_lines}\n值域参考:\n{val_lines}"
            )

        golden_hits = self.hub.golden_retriever.search(query, top_k=2)
        few_shot_blocks = [
            f"示例问句: {g.question}\n参考SQL: {g.sql}" for _, _, g in golden_hits
        ]
        return "\n\n".join(schema_blocks), "\n\n".join(few_shot_blocks), matched_tables, total_pruned_cols

    def execute(
        self,
        grounded: GroundedQuery,
        user: UserContext,
        token_tracker: Optional[RequestTokenTracker] = None,
    ) -> L2ExecutionOutput:
        schema_ctx, few_shot_ctx, matched_tables, pruned_cols = self._assemble_pruned_3way_rag(
            grounded.raw_query, user.allow_pii_masked, token_tracker=token_tracker
        )

        last_err: str | None = None
        trace_log: List[Dict[str, Any]] = []
        raw_sqls: List[str] = []
        executed_sqls: List[str] = []

        for attempt in range(settings.max_sql_retries + 1):
            candidate_sql = self.llm.generate_l2_sql(
                grounded=grounded,
                schema_context=schema_ctx,
                few_shot_context=few_shot_ctx,
                previous_error=last_err,
                attempt=attempt,
                allow_pii_masked=user.allow_pii_masked,
                token_tracker=token_tracker,
            )
            raw_sqls.append(candidate_sql)

            guard_res = self.guard.validate_and_rewrite(candidate_sql, user)
            safe_sql = guard_res.safe_sql

            try:
                plan = self.executor.explain_query_plan(safe_sql)
                rows = self.executor.execute_select(safe_sql)
                executed_sqls.append(safe_sql)

                # Large Result Observation Offloading (> 5 rows kept out of LLM prompt context!)
                _, offloaded_rows, saved_offload_chars = ContextCleaner.offload_large_result(
                    rows, preview_limit=5
                )
                if token_tracker and saved_offload_chars > 0:
                    token_tracker.add_saved_chars("ptc_offloading", saved_offload_chars)

                trace_log.append(
                    {
                        "tool": "l2_enhanced_text_to_sql",
                        "attempt": attempt + 1,
                        "matched_tables": matched_tables,
                        "pruned_irrelevant_columns": pruned_cols,
                        "offloaded_rows": offloaded_rows,
                        "self_corrected": attempt > 0,
                        "masked_pii_columns": guard_res.masked_columns,
                        "explain_plan": plan,
                    }
                )
                answer = self._format_answer(
                    grounded, rows, self_corrected=attempt > 0, masked_cols=guard_res.masked_columns
                )
                chart = self._build_chart(grounded, rows)
                return L2ExecutionOutput(
                    answer=answer,
                    rows=rows,
                    chart=chart,
                    raw_sqls=raw_sqls,
                    safe_sqls=executed_sqls,
                    trace_log=trace_log,
                    masked_columns=guard_res.masked_columns,
                    pruned_columns_count=pruned_cols,
                    offloaded_rows_count=offloaded_rows,
                )
            except sqlite3.Error as db_err:
                last_err = str(db_err)
                trace_log.append(
                    {
                        "tool": "l2_enhanced_text_to_sql",
                        "attempt": attempt + 1,
                        "error": last_err,
                        "action": "self_correction_retry" if attempt < settings.max_sql_retries else "abort",
                    }
                )
                if attempt >= settings.max_sql_retries:
                    raise RuntimeError(
                        f"L2 SQL execution failed after {settings.max_sql_retries + 1} attempts: {last_err}"
                    ) from db_err

        raise SQLSecurityError("Unreachable execution state in L2 engine.")

    @staticmethod
    def _format_answer(
        grounded: GroundedQuery,
        rows: List[Dict[str, Any]],
        self_corrected: bool,
        masked_cols: List[str],
    ) -> str:
        notes: List[str] = []
        if self_corrected:
            notes.append("已触发执行自反思自动修正字段名")
        if masked_cols:
            notes.append(f"已对敏感列 {masked_cols} 自动实施 AST 动态掩码脱敏")
        note_str = f"（{'；'.join(notes)}）" if notes else ""

        if not rows:
            return f"【灵活探索查询】在您的机构权限范围内，未检索到符合条件的数据。{note_str}"
        lines = [f"【灵活探索查询·受控ADS宽表】共检索到 {len(rows)} 条结果{note_str}："]
        for idx, row in enumerate(rows[:10], 1):
            kv = "，".join(
                f"{k}={v:,.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()
            )
            lines.append(f"  {idx}. {kv}")
        return "\n".join(lines)

    @staticmethod
    def _build_chart(grounded: GroundedQuery, rows: List[Dict[str, Any]]) -> ChartSpec:
        if not rows:
            return ChartSpec(chart_type="table", title="探索查询结果", series_data=[])
        keys = list(rows[0].keys())
        numeric_cols = [k for k in keys if isinstance(rows[0][k], (int, float))]
        dim_cols = [k for k in keys if k not in numeric_cols]
        return ChartSpec(
            chart_type="bar" if dim_cols and numeric_cols else "table",
            title=f"探索分析：{grounded.raw_query[:24]}",
            x_field=dim_cols[0] if dim_cols else None,
            y_fields=numeric_cols,
            series_data=rows,
        )
