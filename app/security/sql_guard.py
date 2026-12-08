"""Industrial-Grade Zero-Trust Recursive SQL AST Security & Cost Guardrail (v2).

Addresses all 4 enterprise database security & performance red-lines in code:
  1. Recursive Query-Block RLS Injection:
     Penetrates CTEs (`WITH c AS (...)`), derived subqueries (`FROM (SELECT ...)`),
     `IN (SELECT ...)` subqueries, `UNION / UNION ALL` branches, and multi-table `JOIN`s
     with table aliases (`FROM ads_fin_core_daily a JOIN dim_org o ON ...`).
     Qualifies `alias.org_id IN (...)` per physical table alias and wraps existing
     `WHERE (cond) AND ...` in parentheses so `OR 1=1` bypasses are mathematically impossible.
  2. Role-Based Dynamic PII Column Masking:
     - Blocks `SELECT *` on PII-bearing tables and blocks PII columns in `WHERE/GROUP BY`.
     - Standard roles (`allow_pii_masked=False`): hard-blocks any PII column reference.
     - Compliance Auditor role (`allow_pii_masked=True`): rewrites `SELECT cust_name, id_card, phone`
       into masked SQL expressions (`张**`, `440301********1234`, `138****8001`).
  3. Static Cost & Anti-Pattern Guard:
     - Blocks Cartesian products (`CROSS JOIN` or comma-join across physical tables).
     - Enforces partition-pruning predicates (`biz_date` / `month_id`) on partitioned fact tables
       to prevent accidental full-table scans from crashing the OLAP cluster.
  4. Mandatory Read-Only & Outer LIMIT Enforcement.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from app.config import settings
from app.models import UserContext
from app.semantic.hub import SemanticHub


class SQLSecurityError(Exception):
    """Raised when a SQL statement violates zero-trust security, PII, or cost guardrails."""


@dataclass
class GuardResult:
    safe_sql: str
    parser_backend: str
    injected_rls_orgs: List[str]
    enforced_limit: int
    masked_columns: List[str] = field(default_factory=list)


FORBIDDEN_KEYWORDS = {
    "DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "CREATE", "TRUNCATE",
    "REPLACE", "ATTACH", "DETACH", "PRAGMA", "VACUUM", "GRANT", "REVOKE",
    "EXEC", "EXECUTE", "OUTFILE", "DUMPFILE", "LOAD_EXTENSION",
}

SQL_CLAUSE_KEYWORDS = {
    "WHERE", "GROUP", "HAVING", "ORDER", "LIMIT", "UNION", "INTERSECT", "EXCEPT",
    "INNER", "LEFT", "RIGHT", "FULL", "CROSS", "JOIN", "ON", "USING", "WINDOW",
}

PII_MASK_TEMPLATES = {
    "cust_name": "(SUBSTR({col}, 1, 1) || '**') AS {alias}",
    "id_card": "(SUBSTR({col}, 1, 6) || '********' || SUBSTR({col}, 15, 4)) AS {alias}",
    "phone": "(SUBSTR({col}, 1, 3) || '****' || SUBSTR({col}, 8, 4)) AS {alias}",
    "card_no": "(SUBSTR({col}, 1, 4) || '********' || SUBSTR({col}, -4)) AS {alias}",
    "bank_account": "(SUBSTR({col}, 1, 4) || '********' || SUBSTR({col}, -4)) AS {alias}",
}


class SQLSecurityGuard:
    """Recursive SQL AST security validator, dynamic PII masker, cost guard & RLS injector."""

    def __init__(self, hub: SemanticHub, enforce_partition_filter: bool = True):
        self.hub = hub
        self.enforce_partition_filter = enforce_partition_filter
        self.allowed_tables: Set[str] = {t.lower() for t in hub.tables.keys()} | {
            "dim_org",
            "dim_calendar",
        }
        self.rls_tables: Set[str] = {
            t.lower() for t, meta in hub.tables.items() if meta.has_org_rls
        }

    @staticmethod
    def _strip_comments(sql: str) -> str:
        no_block = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
        no_line = re.sub(r"--[^\n]*", " ", no_block)
        return re.sub(r"\s+", " ", no_line).strip()

    @staticmethod
    def _mask_string_literals(sql: str) -> Tuple[str, List[str]]:
        """Replace single-quoted string literals with placeholders so regex/parsers never touch literals."""
        literals: List[str] = []

        def repl(m: re.Match) -> str:
            idx = len(literals)
            literals.append(m.group(0))
            return f"__STRLIT_{idx}__"

        masked = re.sub(r"'(?:''|[^'])*'", repl, sql)
        return masked, literals

    @staticmethod
    def _restore_string_literals(sql: str, literals: List[str]) -> str:
        out = sql
        for idx, lit in enumerate(literals):
            out = out.replace(f"__STRLIT_{idx}__", lit)
        return out

    def validate_and_rewrite(self, raw_sql: str, user: UserContext) -> GuardResult:
        cleaned = self._strip_comments(raw_sql)
        if not cleaned:
            raise SQLSecurityError("Empty SQL statement rejected.")

        if cleaned.endswith(";"):
            cleaned = cleaned[:-1].strip()

        masked_sql, literals = self._mask_string_literals(cleaned)
        if ";" in masked_sql:
            raise SQLSecurityError("Stacked multi-statement SQL detected and blocked.")

        rls_orgs = self.hub.expand_org_ids(user.authorized_org_ids)
        if not rls_orgs:
            raise SQLSecurityError(f"User {user.user_id} has empty RLS organization scope.")

        upper_masked = masked_sql.upper()
        if not re.match(r"^(SELECT|WITH)\b", upper_masked):
            raise SQLSecurityError("Only read-only SELECT / WITH..SELECT queries are permitted.")

        tokens = set(re.findall(r"\b[A-Z_]+\b", upper_masked))
        bad_kw = tokens & FORBIDDEN_KEYWORDS
        if bad_kw:
            raise SQLSecurityError(f"Forbidden SQL keyword(s) blocked: {sorted(bad_kw)}")

        # Discover CTE virtual names if query begins with WITH
        cte_names, main_start_pos, rewritten_with_prefix = self._process_with_ctes(
            masked_sql, user, rls_orgs
        )
        masked_columns_accum: List[str] = list(self._last_cte_masked_cols)

        main_body = masked_sql[main_start_pos:].strip()
        rewritten_main, body_masked_cols = self._rewrite_union_or_select(
            main_body, cte_names, user, rls_orgs
        )
        masked_columns_accum.extend(body_masked_cols)

        combined = (
            f"{rewritten_with_prefix} {rewritten_main}".strip()
            if rewritten_with_prefix
            else rewritten_main
        )

        # Enforce outer LIMIT ceiling
        combined, enforced_limit = self._enforce_outer_limit(combined)
        final_sql = self._restore_string_literals(combined, literals)

        return GuardResult(
            safe_sql=final_sql,
            parser_backend="recursive_ast_v2",
            injected_rls_orgs=rls_orgs,
            enforced_limit=enforced_limit,
            masked_columns=sorted(set(masked_columns_accum)),
        )

    # ------------------------------------------------------------------
    # Recursive CTE (`WITH c1 AS (...), c2 AS (...)`) Handler
    # ------------------------------------------------------------------
    def _process_with_ctes(
        self, sql: str, user: UserContext, rls_orgs: List[str]
    ) -> Tuple[Set[str], int, str]:
        self._last_cte_masked_cols: List[str] = []
        if not re.match(r"^WITH\b", sql, flags=re.I):
            return set(), 0, ""

        if re.match(r"^WITH\s+RECURSIVE\b", sql, flags=re.I):
            raise SQLSecurityError("WITH RECURSIVE is blocked to prevent infinite-loop DoS attacks.")

        pos = 4  # after 'WITH'
        n = len(sql)
        cte_names: Set[str] = set()
        rebuilt_ctes: List[str] = []

        while pos < n:
            while pos < n and sql[pos].isspace():
                pos += 1
            m_name = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)\s+AS\s*\(", sql[pos:], flags=re.I)
            if not m_name:
                raise SQLSecurityError("Malformed WITH CTE syntax rejected by AST guard.")

            cte_name = m_name.group(1)
            cte_names.add(cte_name.lower())
            open_paren_idx = pos + m_name.end() - 1
            close_paren_idx = self._find_matching_paren(sql, open_paren_idx)

            inner_cte_sql = sql[open_paren_idx + 1 : close_paren_idx].strip()
            rewritten_inner, m_cols = self._rewrite_union_or_select(
                inner_cte_sql, cte_names - {cte_name.lower()}, user, rls_orgs
            )
            self._last_cte_masked_cols.extend(m_cols)
            rebuilt_ctes.append(f"{cte_name} AS ({rewritten_inner})")

            pos = close_paren_idx + 1
            while pos < n and sql[pos].isspace():
                pos += 1
            if pos < n and sql[pos] == ",":
                pos += 1
                continue
            break

        return cte_names, pos, "WITH " + ", ".join(rebuilt_ctes)

    # ------------------------------------------------------------------
    # Top-level `UNION / INTERSECT / EXCEPT` Splitter & Rewriter
    # ------------------------------------------------------------------
    def _rewrite_union_or_select(
        self,
        sql: str,
        cte_names: Set[str],
        user: UserContext,
        rls_orgs: List[str],
    ) -> Tuple[str, List[str]]:
        parts = self._split_top_level_set_ops(sql)
        if len(parts) == 1:
            return self._rewrite_single_select_block(sql, cte_names, user, rls_orgs)

        rebuilt: List[str] = []
        masked_cols: List[str] = []
        for segment, set_op in parts:
            rw_seg, m_cols = self._rewrite_single_select_block(segment, cte_names, user, rls_orgs)
            masked_cols.extend(m_cols)
            rebuilt.append(rw_seg)
            if set_op:
                rebuilt.append(set_op)
        return " ".join(rebuilt), masked_cols

    def _split_top_level_set_ops(self, sql: str) -> List[Tuple[str, Optional[str]]]:
        """Split `SELECT ... UNION [ALL] SELECT ...` at parenthesis depth 0."""
        depth = 0
        segments: List[Tuple[str, Optional[str]]] = []
        last_start = 0
        i = 0
        n = len(sql)
        pattern = re.compile(r"^(UNION\s+ALL|UNION|INTERSECT|EXCEPT)\b", flags=re.I)

        while i < n:
            ch = sql[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(depth - 1, 0)
            elif depth == 0 and (i == 0 or not (sql[i - 1].isalnum() or sql[i - 1] == "_")):
                m = pattern.match(sql[i:])
                if m:
                    seg = sql[last_start:i].strip()
                    op = m.group(1).upper()
                    segments.append((seg, op))
                    i += m.end()
                    last_start = i
                    continue
            i += 1

        segments.append((sql[last_start:].strip(), None))
        return segments

    # ------------------------------------------------------------------
    # Single `SELECT` Block Structural Parser, Cost/PII Checker & RLS Rewriter
    # ------------------------------------------------------------------
    def _rewrite_single_select_block(
        self,
        sql: str,
        cte_names: Set[str],
        user: UserContext,
        rls_orgs: List[str],
    ) -> Tuple[str, List[str]]:
        sql = sql.strip()
        if not re.match(r"^SELECT\b", sql, flags=re.I):
            raise SQLSecurityError(f"Expected SELECT query block, got: {sql[:30]}")

        # Locate top-level clauses: SELECT <proj> FROM <from_part> [WHERE <w>] [GROUP BY / HAVING / ORDER BY / LIMIT]
        from_pos = self._find_top_level_keyword(sql, r"FROM\b", start=6)
        if from_pos == -1:
            raise SQLSecurityError("SELECT without FROM table is forbidden by enterprise policy.")

        select_proj = sql[6:from_pos].strip()
        after_from = sql[from_pos + 4 :].strip()

        where_rel = self._find_top_level_keyword(after_from, r"WHERE\b")
        tail_rel = self._find_top_level_keyword(
            after_from, r"(?:GROUP\s+BY|HAVING|ORDER\s+BY|LIMIT|WINDOW)\b"
        )

        if where_rel != -1 and (tail_rel == -1 or where_rel < tail_rel):
            from_clause = after_from[:where_rel].strip()
            where_end = tail_rel if tail_rel != -1 else len(after_from)
            where_cond = after_from[where_rel + 5 : where_end].strip()
            tail_clause = after_from[where_end:].strip()
        else:
            from_end = tail_rel if tail_rel != -1 else len(after_from)
            from_clause = after_from[:from_end].strip()
            where_cond = ""
            tail_clause = after_from[from_end:].strip()

        # 1. Recursively rewrite any derived subqueries `(SELECT ...)` inside FROM and WHERE!
        masked_cols: List[str] = []
        from_clause, sub_m1 = self._rewrite_embedded_subqueries(from_clause, cte_names, user, rls_orgs)
        where_cond, sub_m2 = self._rewrite_embedded_subqueries(where_cond, cte_names, user, rls_orgs)
        masked_cols.extend(sub_m1 + sub_m2)

        # 2. Parse physical tables + aliases referenced directly in this FROM/JOIN clause
        table_refs = self._extract_from_tables_and_check_joins(from_clause, cte_names, bool(where_cond))

        # 3. Validate allowlist & PII protection / dynamic masking
        physical_tables = [tbl for tbl, _ in table_refs if tbl not in cte_names]
        for tbl in physical_tables:
            if tbl not in self.allowed_tables:
                raise SQLSecurityError(f"Unauthorized table access blocked: '{tbl}'")

        select_proj, proj_masked = self._check_and_mask_pii(
            select_proj, where_cond, tail_clause, physical_tables, user
        )
        masked_cols.extend(proj_masked)

        # 4. Partition-pruning cost check on large partitioned fact tables
        if self.enforce_partition_filter:
            self._verify_partition_pruning(physical_tables, where_cond, from_clause)

        # 5. Build alias-qualified RLS predicates for all org-scoped physical tables in this block
        rls_in_values = ", ".join(f"'{oid}'" for oid in rls_orgs)
        rls_preds: List[str] = []
        multi_source = len(table_refs) > 1
        for tbl, alias in table_refs:
            if tbl in cte_names:
                continue
            if tbl in self.rls_tables:
                qualifier = f"{alias}." if (alias or multi_source) else ""
                col_ref = f"{alias or tbl}.org_id" if (alias or multi_source) else "org_id"
                rls_preds.append(f"{col_ref} IN ({rls_in_values})")

        # Assemble rewritten WHERE clause (wrapping existing predicate in parens to defeat OR 1=1!)
        final_where = ""
        if rls_preds:
            rls_joined = " AND ".join(rls_preds)
            if where_cond:
                final_where = f"WHERE ({where_cond}) AND {rls_joined}"
            else:
                final_where = f"WHERE {rls_joined}"
        elif where_cond:
            final_where = f"WHERE {where_cond}"

        parts = [f"SELECT {select_proj}", f"FROM {from_clause}"]
        if final_where:
            parts.append(final_where)
        if tail_clause:
            parts.append(tail_clause)
        return " ".join(parts), masked_cols

    def _rewrite_embedded_subqueries(
        self,
        fragment: str,
        cte_names: Set[str],
        user: UserContext,
        rls_orgs: List[str],
    ) -> Tuple[str, List[str]]:
        """Find parenthesized `(SELECT ...)` subqueries at top level of fragment and rewrite recursively."""
        if not fragment or "(" not in fragment:
            return fragment, []

        out: List[str] = []
        masked_cols: List[str] = []
        i = 0
        n = len(fragment)
        while i < n:
            if fragment[i] == "(":
                close_idx = self._find_matching_paren(fragment, i)
                inner = fragment[i + 1 : close_idx].strip()
                if re.match(r"^(SELECT|WITH)\b", inner, flags=re.I):
                    if re.match(r"^WITH\b", inner, flags=re.I):
                        raise SQLSecurityError("Nested WITH inside subquery is disallowed.")
                    rw_inner, m_cols = self._rewrite_union_or_select(inner, cte_names, user, rls_orgs)
                    masked_cols.extend(m_cols)
                    out.append(f"({rw_inner})")
                else:
                    # Could be `(a = 1 OR x IN (SELECT ...))` -> recurse inside parens!
                    rw_nested, m_cols = self._rewrite_embedded_subqueries(inner, cte_names, user, rls_orgs)
                    masked_cols.extend(m_cols)
                    out.append(f"({rw_nested})")
                i = close_idx + 1
            else:
                out.append(fragment[i])
                i += 1
        return "".join(out), masked_cols

    def _extract_from_tables_and_check_joins(
        self, from_clause: str, cte_names: Set[str], has_where: bool
    ) -> List[Tuple[str, Optional[str]]]:
        """Extract `(table_name_lower, alias_or_none)` at depth 0 and detect Cartesian products."""
        # Mask parenthesized derived subqueries `(SELECT ...)` so we only inspect depth-0 tokens
        stripped_parens = self._blank_parentheses(from_clause)

        # Cost Guard 1: Comma-join Cartesian check (`FROM t1, t2`)
        if "," in stripped_parens:
            raise SQLSecurityError(
                "Implicit comma-join (FROM t1, t2) blocked by cost guard: use explicit JOIN ... ON."
            )

        # Cost Guard 2: Explicit CROSS JOIN check (allowed ONLY across virtual single-row CTEs)
        if re.search(r"\bCROSS\s+JOIN\b", stripped_parens, flags=re.I):
            tokens_around = [
                m.lower()
                for m in re.findall(
                    r"(?:^|\bJOIN\s+)([a-zA-Z_][a-zA-Z0-9_]*)", stripped_parens, flags=re.I
                )
            ]
            if any(t not in cte_names for t in tokens_around):
                raise SQLSecurityError(
                    "Cartesian CROSS JOIN on physical warehouse tables blocked by OLAP cost guard."
                )

        # Split by JOIN keywords at depth 0 to inspect each table source and verify ON/USING presence
        join_splits = re.split(
            r"\b((?:INNER\s+|LEFT\s+(?:OUTER\s+)?|RIGHT\s+(?:OUTER\s+)?|FULL\s+(?:OUTER\s+)?|CROSS\s+)?JOIN)\b",
            stripped_parens,
            flags=re.I,
        )

        refs: List[Tuple[str, Optional[str]]] = []
        for idx in range(0, len(join_splits), 2):
            seg = join_splits[idx].strip()
            join_kw = join_splits[idx - 1].upper() if idx > 0 else None

            if join_kw and "CROSS" not in join_kw:
                if not re.search(r"\b(ON|USING)\b", seg, flags=re.I):
                    raise SQLSecurityError(f"JOIN without ON/USING predicate blocked: '{seg}'")

            # Strip ON / USING tail before extracting `table [AS] [alias]`
            head = re.split(r"\b(?:ON|USING)\b", seg, maxsplit=1, flags=re.I)[0].strip()
            if not head or head.startswith("__PAREN"):
                # Derived subquery `(SELECT ...) sub`
                continue

            m_tbl = re.match(
                r"^([a-zA-Z_][a-zA-Z0-9_]*)(?:\s+(?:AS\s+)?([a-zA-Z_][a-zA-Z0-9_]*))?$",
                head,
                flags=re.I,
            )
            if m_tbl:
                tbl = m_tbl.group(1).lower()
                alias = m_tbl.group(2)
                if alias and alias.upper() in SQL_CLAUSE_KEYWORDS:
                    alias = None
                refs.append((tbl, alias))

        return refs

    def _check_and_mask_pii(
        self,
        select_proj: str,
        where_cond: str,
        tail_clause: str,
        physical_tables: List[str],
        user: UserContext,
    ) -> Tuple[str, List[str]]:
        has_pii_table = any(
            self.hub.tables.get(t) and self.hub.tables[t].pii_columns for t in physical_tables
        )
        if has_pii_table and re.search(r"(?:^|,|\s)(?:[a-zA-Z0-9_]+\.)?\*(?:$|\s|,)", select_proj):
            raise SQLSecurityError("SELECT * is strictly forbidden on tables containing PII columns.")

        # Never allow PII columns in WHERE / GROUP BY / HAVING / ORDER BY (prevents blind probing!)
        non_proj = f"{where_cond} {tail_clause}".lower()
        for pii in self.hub.pii_columns:
            if re.search(rf"\b{re.escape(pii)}\b", non_proj):
                raise SQLSecurityError(
                    f"PII column '{pii}' is forbidden in filter/grouping predicates (anti-probing rule)."
                )

        # Inspect SELECT projection items
        proj_lower = select_proj.lower()
        referenced_pii = [
            pii for pii in self.hub.pii_columns if re.search(rf"\b{re.escape(pii)}\b", proj_lower)
        ]
        if not referenced_pii:
            return select_proj, []

        if not user.allow_pii_masked:
            raise SQLSecurityError(
                f"PII column(s) {sorted(referenced_pii)} raw access blocked for role '{user.role}'."
            )

        # Role has `allow_pii_masked=True` (e.g. COMPLIANCE_AUDITOR) -> AST Dynamic Column Masking!
        items = self._split_top_level_commas(select_proj)
        rewritten_items: List[str] = []
        masked_applied: List[str] = []
        for item in items:
            matched_col: Optional[str] = None
            col_expr = item.strip()
            # Match bare `[alias.]pii_col [AS alias_out]`
            m_col = re.match(
                r"^([a-zA-Z_][a-zA-Z0-9_]*\.)?([a-zA-Z_][a-zA-Z0-9_]*)(?:\s+(?:AS\s+)?([a-zA-Z_][a-zA-Z0-9_]*))?$",
                col_expr,
                flags=re.I,
            )
            if m_col and m_col.group(2).lower() in self.hub.pii_columns:
                prefix = m_col.group(1) or ""
                matched_col = m_col.group(2).lower()
                out_alias = m_col.group(3) or matched_col
                tmpl = PII_MASK_TEMPLATES[matched_col]
                rewritten_items.append(tmpl.format(col=f"{prefix}{matched_col}", alias=out_alias))
                masked_applied.append(matched_col)
            elif any(re.search(rf"\b{re.escape(p)}\b", col_expr.lower()) for p in self.hub.pii_columns):
                # Block arbitrary expressions wrapping PII (e.g. HEX(id_card)) to prevent mask bypass!
                raise SQLSecurityError(
                    f"Arbitrary expression over PII column '{col_expr}' blocked; select bare column for governed masking."
                )
            else:
                rewritten_items.append(col_expr)

        return ", ".join(rewritten_items), masked_applied

    def _verify_partition_pruning(
        self, physical_tables: List[str], where_cond: str, from_clause: str
    ) -> None:
        combined_pred = f"{where_cond} {from_clause}".lower()
        for tbl in physical_tables:
            meta = self.hub.tables.get(tbl)
            if not meta or not meta.partition_columns:
                continue
            if not any(
                re.search(rf"\b{re.escape(pcol.lower())}\b", combined_pred)
                for pcol in meta.partition_columns
            ):
                raise SQLSecurityError(
                    f"Full-table scan blocked on partitioned fact table '{tbl}': "
                    f"query must filter on partition key {meta.partition_columns}."
                )

    @staticmethod
    def _enforce_outer_limit(sql: str) -> Tuple[str, int]:
        enforced = settings.default_row_limit
        m = re.search(r"\bLIMIT\s+(\d+)\s*$", sql, flags=re.I)
        if m:
            req = int(m.group(1))
            enforced = min(max(req, 1), settings.max_row_limit)
            sql = re.sub(r"\bLIMIT\s+\d+\s*$", f"LIMIT {enforced}", sql, flags=re.I)
        else:
            sql = f"{sql} LIMIT {enforced}"
        return sql, enforced

    # ------------------------------------------------------------------
    # Lexical Parenthesis Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _find_matching_paren(s: str, open_idx: int) -> int:
        depth = 0
        for i in range(open_idx, len(s)):
            if s[i] == "(":
                depth += 1
            elif s[i] == ")":
                depth -= 1
                if depth == 0:
                    return i
        raise SQLSecurityError("Unbalanced parentheses in SQL statement.")

    @staticmethod
    def _find_top_level_keyword(s: str, kw_regex: str, start: int = 0) -> int:
        depth = 0
        pattern = re.compile(r"^" + kw_regex, flags=re.I)
        for i in range(start, len(s)):
            ch = s[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(depth - 1, 0)
            elif depth == 0 and (i == 0 or not (s[i - 1].isalnum() or s[i - 1] == "_")):
                if pattern.match(s[i:]):
                    return i
        return -1

    @classmethod
    def _blank_parentheses(cls, s: str) -> str:
        out: List[str] = []
        i = 0
        while i < len(s):
            if s[i] == "(":
                end = cls._find_matching_paren(s, i)
                out.append("__PAREN_EXPR__")
                i = end + 1
            else:
                out.append(s[i])
                i += 1
        return "".join(out)

    @staticmethod
    def _split_top_level_commas(s: str) -> List[str]:
        parts: List[str] = []
        depth = 0
        last = 0
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(depth - 1, 0)
            elif ch == "," and depth == 0:
                parts.append(s[last:i].strip())
                last = i + 1
        parts.append(s[last:].strip())
        return [p for p in parts if p]
