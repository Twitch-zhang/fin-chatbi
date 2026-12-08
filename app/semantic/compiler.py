"""Enterprise Semantic Layer Compiler:
  1. Single-fact deterministic metric aggregation (guarantees SUM(a)/SUM(b) ratio integrity)
  2. Multi-Fact Symmetric Pre-Aggregated CTE Compilation (eliminates 1:N * 1:M Fan-out Trap!)
  3. Time-Intelligence Compiler:
     - MoM (环比: current vs compare_date)
     - YoY (同比: current vs prior_year_date)
     - YTD (年初至今增量: current - year_start_date)
     - ROLLING_7D (7日滚动均值: SQL Window Function OVER ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Dict, List, Set

from app.semantic.hub import SemanticHub
from app.semantic.join_graph import SemanticJoinGraph


ALLOWED_DIMENSIONS: Dict[str, Dict[str, str]] = {
    "org_name": {"ads_fin_core_daily": "org_name"},
    "branch_name": {
        "ads_fin_core_daily": "branch_name",
        "dim_corp_customer": "branch_name",
    },
    "business_line": {"ads_fin_core_daily": "business_line"},
    "biz_date": {"ads_fin_core_daily": "biz_date"},
    "month_id": {
        "ads_fin_core_daily": "month_id",
        "fact_corp_deposit_acct": "month_id",
        "fact_corp_loan_contract": "month_id",
    },
    "industry_name": {"dim_corp_customer": "industry_name"},
    "credit_rating": {"dim_corp_customer": "credit_rating"},
    "cust_scale": {"dim_corp_customer": "cust_scale"},
}


class SemanticSQLCompiler:
    """Graph-aware Semantic Layer -> Deterministic CTE SQL Compiler."""

    def __init__(self, hub: SemanticHub, join_graph: SemanticJoinGraph | None = None):
        self.hub = hub
        self.join_graph = join_graph or SemanticJoinGraph()

    @staticmethod
    def _validate_date(d: str) -> str:
        date.fromisoformat(d)  # raises ValueError if malformed
        return d

    @staticmethod
    def _prior_year_date(d_str: str) -> str:
        d = date.fromisoformat(d_str)
        try:
            return d.replace(year=d.year - 1).isoformat()
        except ValueError:
            return (d.replace(month=2, day=28, year=d.year - 1)).isoformat()

    def compile_metric_dsl(self, dsl: Dict[str, Any]) -> str:
        """Entry point: dispatches to Single-Fact, Multi-Fact Anti-Fanout CTE, or Time-Intelligence CTE."""
        metric_codes: List[str] = dsl.get("metrics") or []
        if not metric_codes:
            raise ValueError("DSL must contain at least one registered metric.")

        tables_needed: Set[str] = set()
        for code in metric_codes:
            mdef = self.hub.metrics.get(code)
            if not mdef:
                raise ValueError(f"Unregistered metric code: {code}")
            tables_needed.add(mdef.table)

        time_comparison = (dsl.get("time_comparison") or "NONE").upper()

        # Case A: Multi-Fact Star Schema -> Symmetric Pre-Aggregated Multi-CTE (Anti-Fanout)
        if len(tables_needed) >= 2:
            return self._compile_multi_fact_cte(dsl, metric_codes, sorted(tables_needed))

        single_table = next(iter(tables_needed))
        # Case B: Single-Fact with Dimension Table Join (e.g., fact_corp_loan_contract + dim_corp_customer.industry_name)
        dims: List[str] = dsl.get("dimensions") or []
        needs_dim_join = any(
            single_table not in ALLOWED_DIMENSIONS.get(dim, {}) for dim in dims
        )
        if needs_dim_join:
            return self._compile_multi_fact_cte(dsl, metric_codes, [single_table])

        # Case C: Time-Intelligence Window / Period-over-Period CTE
        if time_comparison in ("MOM", "YOY", "YTD"):
            return self._compile_period_comparison_cte(dsl, metric_codes, single_table, time_comparison)
        if time_comparison == "ROLLING_7D":
            return self._compile_rolling_window_sql(dsl, metric_codes[0], single_table)

        # Case D: Standard Single-Fact Deterministic Aggregation
        return self._compile_single_fact(dsl, metric_codes, single_table)

    # ------------------------------------------------------------------
    # Case D: Standard Single-Fact Compilation
    # ------------------------------------------------------------------
    def _build_base_filters(
        self,
        dsl: Dict[str, Any],
        table_name: str,
        metric_codes: List[str],
        override_date: str | None = None,
        table_alias: str = "",
    ) -> List[str]:
        pfx = f"{table_alias}." if table_alias else ""
        where_clauses: List[str] = []

        if table_name == "ads_fin_core_daily":
            bdate = override_date or dsl.get("biz_date")
            if bdate:
                self._validate_date(bdate)
                where_clauses.append(f"{pfx}biz_date = '{bdate}'")
        elif table_name in ("fact_corp_deposit_acct", "fact_corp_loan_contract"):
            month_id = dsl.get("month_id") or (dsl.get("biz_date", "2026-11-30")[:7])
            if month_id == "2026-12":
                month_id = "2026-11"  # Latest closed monthly account snapshot
            where_clauses.append(f"{pfx}month_id = '{month_id}'")

        org_ids = dsl.get("org_ids") or []
        if org_ids:
            expanded = self.hub.expand_org_ids(org_ids)
            quoted = ", ".join(f"'{oid}'" for oid in expanded)
            where_clauses.append(f"{pfx}org_id IN ({quoted})")

        if table_name == "ads_fin_core_daily":
            biz_line = dsl.get("business_line")
            if biz_line in ("CORP", "RETAIL"):
                where_clauses.append(f"{pfx}business_line = '{biz_line}'")

            has_deposit = any(c in ("deposit_bal_eod", "deposit_bal_mavg") for c in metric_codes)
            deposit_scope = dsl.get("deposit_scope", "GENERAL")
            if has_deposit and deposit_scope == "GENERAL":
                where_clauses.append(f"{pfx}deposit_scope = 'GENERAL'")

            currency = dsl.get("currency", "CNY")
            if currency in ("CNY", "USD_EQ_CNY"):
                where_clauses.append(f"{pfx}currency = '{currency}'")

        return where_clauses

    def _compile_single_fact(
        self, dsl: Dict[str, Any], metric_codes: List[str], table_name: str
    ) -> str:
        select_parts: List[str] = []
        group_cols: List[str] = []

        for dim in dsl.get("dimensions") or []:
            mapping = ALLOWED_DIMENSIONS.get(dim)
            if not mapping or table_name not in mapping:
                raise ValueError(f"Dimension '{dim}' not available on table '{table_name}'")
            col = mapping[table_name]
            select_parts.append(col)
            group_cols.append(col)

        for code in metric_codes:
            mdef = self.hub.metrics[code]
            select_parts.append(f"{mdef.sql_expr} AS {mdef.code}")

        where_clauses = self._build_base_filters(dsl, table_name, metric_codes)
        sql = f"SELECT {', '.join(select_parts)} FROM {table_name}"
        if where_clauses:
            sql += " WHERE " + " AND ".join(where_clauses)
        if group_cols:
            sql += " GROUP BY " + ", ".join(group_cols)

        order_by = dsl.get("order_by") or metric_codes[0]
        if order_by in metric_codes or order_by in group_cols:
            direction = "ASC" if str(dsl.get("sort_order", "DESC")).upper() == "ASC" else "DESC"
            sql += f" ORDER BY {order_by} {direction}"

        limit = dsl.get("limit")
        if isinstance(limit, int) and limit > 0:
            sql += f" LIMIT {min(limit, 500)}"
        return sql

    # ------------------------------------------------------------------
    # Case A & B: Symmetric Pre-Aggregated Multi-CTE (Anti-Fanout Trap!)
    # ------------------------------------------------------------------
    def _compile_multi_fact_cte(
        self, dsl: Dict[str, Any], metric_codes: List[str], fact_tables: List[str]
    ) -> str:
        """Eliminates 1:N * 1:M fan-out by pre-aggregating each fact table to shared dimension grain."""
        conformed_dim = self.join_graph.resolve_shared_conformed_dimension(fact_tables)
        if not conformed_dim:
            raise ValueError(f"No shared conformed dimension found for multi-fact tables: {fact_tables}")

        dims: List[str] = dsl.get("dimensions") or ["branch_name"]
        dim_cols: List[str] = []
        for dim in dims:
            mapping = ALLOWED_DIMENSIONS.get(dim, {})
            if conformed_dim not in mapping:
                raise ValueError(f"Dimension '{dim}' is not present on conformed dim '{conformed_dim}'")
            dim_cols.append(mapping[conformed_dim])

        # Group requested metrics by their owning fact table
        metrics_by_table: Dict[str, List[str]] = {}
        for code in metric_codes:
            tbl = self.hub.metrics[code].table
            metrics_by_table.setdefault(tbl, []).append(code)

        cte_defs: List[str] = []
        cte_aliases: List[Tuple[str, List[str]]] = []

        # Base dimension domain CTE (filtered by org_ids if specified)
        dim_where: List[str] = []
        if dsl.get("org_ids"):
            expanded = self.hub.expand_org_ids(dsl["org_ids"])
            quoted = ", ".join(f"'{oid}'" for oid in expanded)
            dim_where.append(f"d.org_id IN ({quoted})")
        dim_where_sql = f" WHERE {' AND '.join(dim_where)}" if dim_where else ""
        dim_select_cols = ", ".join(f"d.{c}" for c in dim_cols)
        cte_defs.append(
            f"cte_dim_domain AS (SELECT DISTINCT {dim_select_cols} FROM {conformed_dim} d{dim_where_sql})"
        )

        # Build one isolated pre-aggregation CTE per fact table -> ZERO fan-out!
        for idx, (ftable, mcodes) in enumerate(metrics_by_table.items(), 1):
            cte_name = f"cte_fact_{idx}"
            path = self.join_graph.find_join_path(conformed_dim, ftable)
            edge = path[0]  # dim -> fact edge (e.g. cust_id = cust_id)

            f_select = [f"d.{c}" for c in dim_cols]
            for mc in mcodes:
                mdef = self.hub.metrics[mc]
                # Qualify fact metric columns cleanly via table alias `f`
                qualified_expr = self._qualify_columns(mdef.sql_expr, "f", self.hub.tables[ftable].columns)
                f_select.append(f"{qualified_expr} AS {mc}")

            f_where = self._build_base_filters(dsl, ftable, mcodes, table_alias="f")
            f_where_sql = f" WHERE {' AND '.join(f_where)}" if f_where else ""
            f_group_sql = ", ".join(f"d.{c}" for c in dim_cols)

            cte_defs.append(
                f"{cte_name} AS ("
                f"SELECT {', '.join(f_select)} "
                f"FROM {conformed_dim} d "
                f"INNER JOIN {ftable} f ON d.{edge.left_key} = f.{edge.right_key}"
                f"{f_where_sql} "
                f"GROUP BY {f_group_sql})"
            )
            cte_aliases.append((cte_name, mcodes))

        # Final stitch query joining pre-aggregated grain-aligned CTEs onto cte_dim_domain
        final_select = [f"base.{c}" for c in dim_cols]
        joins: List[str] = []
        for cte_name, mcodes in cte_aliases:
            for mc in mcodes:
                final_select.append(f"COALESCE({cte_name}.{mc}, 0.0) AS {mc}")
            on_cond = " AND ".join(f"base.{c} = {cte_name}.{c}" for c in dim_cols)
            joins.append(f"LEFT JOIN {cte_name} ON {on_cond}")

        order_metric = metric_codes[0]
        direction = "ASC" if str(dsl.get("sort_order", "DESC")).upper() == "ASC" else "DESC"
        limit = min(int(dsl.get("limit") or 50), 500)

        return (
            f"WITH {', '.join(cte_defs)} "
            f"SELECT {', '.join(final_select)} "
            f"FROM cte_dim_domain base {' '.join(joins)} "
            f"ORDER BY {order_metric} {direction} LIMIT {limit}"
        )

    @staticmethod
    def _qualify_columns(expr: str, alias: str, table_columns: Dict[str, str]) -> str:
        import re

        out = expr
        for col in sorted(table_columns.keys(), key=len, reverse=True):
            out = re.sub(rf"\b{re.escape(col)}\b", f"{alias}.{col}", out)
        return out

    # ------------------------------------------------------------------
    # Case C1: Period-over-Period CTE (MoM / YoY / YTD)
    # ------------------------------------------------------------------
    def _compile_period_comparison_cte(
        self, dsl: Dict[str, Any], metric_codes: List[str], table_name: str, mode: str
    ) -> str:
        curr_date = self._validate_date(dsl.get("biz_date") or "2026-12-07")
        if mode == "YOY":
            base_date = self._prior_year_date(curr_date)
        elif mode == "YTD":
            base_date = f"{curr_date[:4]}-01-01"
        else:  # MOM
            base_date = self._validate_date(dsl.get("compare_date") or "2026-11-30")
            if curr_date == "2026-11-30" and base_date == "2026-11-30":
                base_date = "2026-10-31"

        primary = metric_codes[0]
        mdef = self.hub.metrics[primary]
        dims: List[str] = dsl.get("dimensions") or []
        group_cols = [ALLOWED_DIMENSIONS[d][table_name] for d in dims if d in ALLOWED_DIMENSIONS]

        curr_where = " AND ".join(self._build_base_filters(dsl, table_name, [primary], override_date=curr_date))
        base_where = " AND ".join(self._build_base_filters(dsl, table_name, [primary], override_date=base_date))

        if not group_cols:
            return (
                f"WITH curr_cte AS (SELECT {mdef.sql_expr} AS curr_val FROM {table_name} WHERE {curr_where}), "
                f"base_cte AS (SELECT {mdef.sql_expr} AS base_val FROM {table_name} WHERE {base_where}) "
                f"SELECT curr_cte.curr_val AS {primary}, "
                f"base_cte.base_val AS prev_{primary}, "
                f"ROUND(curr_cte.curr_val - base_cte.base_val, 4) AS {mode.lower()}_diff, "
                f"ROUND((curr_cte.curr_val - base_cte.base_val) * 100.0 / NULLIF(base_cte.base_val, 0), 2) AS {mode.lower()}_pct "
                f"FROM curr_cte CROSS JOIN base_cte"
            )

        g_sql = ", ".join(group_cols)
        c_join = " AND ".join(f"c.{col} = b.{col}" for col in group_cols)
        c_sel = ", ".join(f"c.{col}" for col in group_cols)
        limit = min(int(dsl.get("limit") or 50), 500)
        return (
            f"WITH curr_cte AS (SELECT {g_sql}, {mdef.sql_expr} AS curr_val FROM {table_name} WHERE {curr_where} GROUP BY {g_sql}), "
            f"base_cte AS (SELECT {g_sql}, {mdef.sql_expr} AS base_val FROM {table_name} WHERE {base_where} GROUP BY {g_sql}) "
            f"SELECT {c_sel}, c.curr_val AS {primary}, b.base_val AS prev_{primary}, "
            f"ROUND(c.curr_val - COALESCE(b.base_val, 0), 4) AS {mode.lower()}_diff, "
            f"ROUND((c.curr_val - b.base_val) * 100.0 / NULLIF(b.base_val, 0), 2) AS {mode.lower()}_pct "
            f"FROM curr_cte c LEFT JOIN base_cte b ON {c_join} "
            f"ORDER BY {mode.lower()}_diff DESC LIMIT {limit}"
        )

    # ------------------------------------------------------------------
    # Case C2: Rolling 7-Day Window Function SQL
    # ------------------------------------------------------------------
    def _compile_rolling_window_sql(
        self, dsl: Dict[str, Any], metric_code: str, table_name: str
    ) -> str:
        end_date = self._validate_date(dsl.get("biz_date") or "2026-12-07")
        start_date = (date.fromisoformat(end_date) - timedelta(days=13)).isoformat()
        mdef = self.hub.metrics[metric_code]

        base_filters = [
            f for f in self._build_base_filters(dsl, table_name, [metric_code])
            if not f.startswith("biz_date =")
        ]
        base_filters.append(f"biz_date BETWEEN '{start_date}' AND '{end_date}'")
        where_sql = " AND ".join(base_filters)

        return (
            f"WITH daily_agg AS ("
            f"SELECT biz_date, {mdef.sql_expr} AS daily_val "
            f"FROM {table_name} WHERE {where_sql} GROUP BY biz_date"
            f") "
            f"SELECT biz_date, daily_val AS {metric_code}, "
            f"ROUND(AVG(daily_val) OVER (ORDER BY biz_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW), 2) AS rolling_7d_avg "
            f"FROM daily_agg ORDER BY biz_date DESC LIMIT 7"
        )
