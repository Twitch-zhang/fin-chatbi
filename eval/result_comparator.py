"""Canonical ResultSet Equivalence Comparator for Text-to-SQL Execution Accuracy (EX).

Unlike toy string/row-count checks, this comparator evaluates true mathematical equivalence
between a system's output rows and the ground-truth ResultSet produced by a Golden SQL:
  - Column-alias agnostic: aligns row tuples by canonicalized value types (strings + rounded floats)
  - Floating-point tolerance: accepts absolute tolerance `abs_tol` or relative tolerance `rel_tol`
  - Order-sensitive (`check_order=True` for Top-N rankings) or multiset order-insensitive
    (`check_order=False` for GROUP BY aggregations)
  - Subset projection support: allows system output to include extra auxiliary columns
    (e.g., `prev_val`, `mom_pct`) as long as all gold columns match 1-to-1!
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple


def _values_close(a: Any, b: Any, abs_tol: float = 0.05, rel_tol: float = 1e-4) -> bool:
    if a is None and b is None:
        return True
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=abs_tol)
    return str(a).strip() == str(b).strip()


def _columns_match(
    sys_col_vals: Sequence[Any],
    gold_col_vals: Sequence[Any],
    abs_tol: float,
    rel_tol: float,
) -> bool:
    if len(sys_col_vals) != len(gold_col_vals):
        return False
    return all(_values_close(s, g, abs_tol=abs_tol, rel_tol=rel_tol) for s, g in zip(sys_col_vals, gold_col_vals))


def _sort_key_for_row(row_tuple: Tuple[Any, ...]) -> Tuple[Any, ...]:
    out = []
    for v in row_tuple:
        if v is None:
            out.append((0, ""))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append((1, round(float(v), 2)))
        else:
            out.append((2, str(v).strip()))
    return tuple(out)


def result_sets_equivalent(
    system_rows: List[Dict[str, Any]],
    gold_rows: List[Dict[str, Any]],
    check_order: bool = False,
    abs_tol: float = 0.05,
    rel_tol: float = 1e-4,
    allow_superset_cols: bool = True,
) -> Tuple[bool, str]:
    """Compare system ResultSet against Golden SQL ResultSet for Execution Accuracy (EX)."""
    if len(system_rows) != len(gold_rows):
        return False, f"Row count mismatch: system={len(system_rows)} vs gold={len(gold_rows)}"
    if not gold_rows:
        return True, "Both empty"

    gold_cols = list(gold_rows[0].keys())
    sys_cols = list(system_rows[0].keys())
    if not allow_superset_cols and len(sys_cols) != len(gold_cols):
        return False, f"Column count mismatch: system={len(sys_cols)} vs gold={len(gold_cols)}"
    if len(sys_cols) < len(gold_cols):
        return False, f"System has fewer columns ({len(sys_cols)}) than gold ({len(gold_cols)})"

    # Build row matrices; if order-insensitive, sort rows canonically on single-row or Try column alignment
    if check_order:
        gold_matrix = [tuple(r[c] for c in gold_cols) for r in gold_rows]
        sys_matrix = [tuple(r[c] for c in sys_cols) for r in system_rows]
        return _match_column_injection(sys_matrix, gold_matrix, abs_tol, rel_tol)

    # Order-insensitive multiset matching: sort both by string dimensions first, then numeric values
    # Because column names may differ, test bipartite column assignment after sorting by candidate mapping
    gold_col_vectors = [[r[c] for r in gold_rows] for c in gold_cols]
    sys_col_vectors = [[r[c] for r in system_rows] for c in sys_cols]

    # Fast check: find for each gold column at least one sys column with matching multiset of values
    candidate_sys_indices: List[List[int]] = []
    for g_vec in gold_col_vectors:
        g_sorted = sorted(g_vec, key=lambda x: _sort_key_for_row((x,)))
        matches = []
        for s_idx, s_vec in enumerate(sys_col_vectors):
            s_sorted = sorted(s_vec, key=lambda x: _sort_key_for_row((x,)))
            if _columns_match(s_sorted, g_sorted, abs_tol, rel_tol):
                matches.append(s_idx)
        if not matches:
            return False, "Column value multiset mismatch against Golden ResultSet"
        candidate_sys_indices.append(matches)

    # Verify coherent row-level alignment via backtracking over candidate column mappings
    used: set[int] = set()
    chosen: List[int] = []

    def backtrack(g_idx: int) -> bool:
        if g_idx == len(gold_cols):
            proj_sys = [tuple(system_rows[r_i][sys_cols[c_i]] for c_i in chosen) for r_i in range(len(system_rows))]
            proj_gold = [tuple(gold_rows[r_i][c] for c in gold_cols) for r_i in range(len(gold_rows))]
            proj_sys.sort(key=_sort_key_for_row)
            proj_gold.sort(key=_sort_key_for_row)
            for sr, gr in zip(proj_sys, proj_gold):
                if not all(_values_close(a, b, abs_tol, rel_tol) for a, b in zip(sr, gr)):
                    return False
            return True

        for s_idx in candidate_sys_indices[g_idx]:
            if s_idx not in used:
                used.add(s_idx)
                chosen.append(s_idx)
                if backtrack(g_idx + 1):
                    return True
                chosen.pop()
                used.remove(s_idx)
        return False

    if backtrack(0):
        return True, "Exact ResultSet multiset equivalence"
    return False, "Row-tuple correlation mismatch across columns"


def _match_column_injection(
    sys_matrix: List[Tuple[Any, ...]],
    gold_matrix: List[Tuple[Any, ...]],
    abs_tol: float,
    rel_tol: float,
) -> Tuple[bool, str]:
    n_rows = len(gold_matrix)
    n_gold = len(gold_matrix[0])
    n_sys = len(sys_matrix[0])

    used: set[int] = set()

    def dfs(g_col: int) -> bool:
        if g_col == n_gold:
            return True
        g_vec = [gold_matrix[r][g_col] for r in range(n_rows)]
        for s_col in range(n_sys):
            if s_col in used:
                continue
            s_vec = [sys_matrix[r][s_col] for r in range(n_rows)]
            if _columns_match(s_vec, g_vec, abs_tol, rel_tol):
                used.add(s_col)
                if dfs(g_col + 1):
                    return True
                used.remove(s_col)
        return False

    if dfs(0):
        return True, "Ordered ResultSet equivalence"
    return False, "Ordered ResultSet mismatch"
