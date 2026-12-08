"""Semantic Join Graph with BFS Pathfinding & Chasm/Fan-out Trap Detection.

Why this matters in enterprise ChatBI interviews:
  In star/snowflake schemas, joining two 1:N fact tables (e.g., `fact_corp_deposit_acct`
  and `fact_corp_loan_contract`) through a shared conformed dimension (`dim_corp_customer`)
  creates an N*M Cartesian fan-out per customer, silently multiplying `SUM()` metrics!

  This module models table cardinalities as a directed multigraph:
    - Finds shortest join paths via BFS from any base dimension to target fact tables.
    - Automatically detects Chasm/Fan-out traps whenever >= 2 distinct `ONE_TO_MANY`
      fact tables are requested in one query, instructing the compiler to emit
      Symmetric Pre-Aggregated Multi-CTE SQL instead of a naive flat JOIN.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Set, Tuple

Cardinality = Literal["ONE_TO_ONE", "ONE_TO_MANY", "MANY_TO_ONE"]


@dataclass(frozen=True)
class JoinEdge:
    left_table: str
    right_table: str
    left_key: str
    right_key: str
    cardinality: Cardinality  # From left_table -> right_table perspective


class SemanticJoinGraph:
    """Schema topology graph for join path discovery and fan-out trap detection."""

    def __init__(self) -> None:
        self.adj: Dict[str, List[JoinEdge]] = {}
        self.table_roles: Dict[str, Literal["DIM", "FACT"]] = {}
        self._register_default_topology()

    def register_table(self, table: str, role: Literal["DIM", "FACT"]) -> None:
        self.table_roles[table] = role
        self.adj.setdefault(table, [])

    def add_relationship(
        self,
        dim_table: str,
        fact_table: str,
        dim_key: str,
        fact_key: str,
    ) -> None:
        """Register bidirectional 1:N (DIM -> FACT) and N:1 (FACT -> DIM) edges."""
        self.adj.setdefault(dim_table, []).append(
            JoinEdge(dim_table, fact_table, dim_key, fact_key, "ONE_TO_MANY")
        )
        self.adj.setdefault(fact_table, []).append(
            JoinEdge(fact_table, dim_table, fact_key, dim_key, "MANY_TO_ONE")
        )

    def _register_default_topology(self) -> None:
        self.register_table("dim_org", "DIM")
        self.register_table("dim_calendar", "DIM")
        self.register_table("dim_corp_customer", "DIM")
        self.register_table("ads_fin_core_daily", "FACT")
        self.register_table("ads_cust_hnw_profile", "FACT")
        self.register_table("ads_wealth_aum_monthly", "FACT")
        self.register_table("fact_corp_deposit_acct", "FACT")
        self.register_table("fact_corp_loan_contract", "FACT")

        # Star/Snowflake edges
        self.add_relationship("dim_org", "ads_fin_core_daily", "org_id", "org_id")
        self.add_relationship("dim_calendar", "ads_fin_core_daily", "biz_date", "biz_date")
        self.add_relationship("dim_org", "dim_corp_customer", "org_id", "org_id")
        # Classic Chasm Trap: 1 customer -> N deposit accounts AND 1 customer -> M loan contracts
        self.add_relationship("dim_corp_customer", "fact_corp_deposit_acct", "cust_id", "cust_id")
        self.add_relationship("dim_corp_customer", "fact_corp_loan_contract", "cust_id", "cust_id")

    def find_join_path(self, source: str, target: str) -> List[JoinEdge]:
        """BFS shortest join path between source and target tables."""
        if source == target:
            return []
        if source not in self.adj or target not in self.adj:
            raise ValueError(f"Table not registered in JoinGraph: {source} -> {target}")

        queue: deque[Tuple[str, List[JoinEdge]]] = deque([(source, [])])
        visited: Set[str] = {source}
        while queue:
            curr, path = queue.popleft()
            for edge in self.adj.get(curr, []):
                if edge.right_table == target:
                    return path + [edge]
                if edge.right_table not in visited:
                    visited.add(edge.right_table)
                    queue.append((edge.right_table, path + [edge]))
        raise ValueError(f"No valid join path between {source} and {target}")

    def has_fanout_trap(self, base_table: str, required_tables: Set[str]) -> Tuple[bool, List[str]]:
        """Detect whether joining `required_tables` from `base_table` triggers a 1:N + 1:M fan-out."""
        one_to_many_targets: List[str] = []
        for tbl in sorted(required_tables):
            if tbl == base_table:
                continue
            path = self.find_join_path(base_table, tbl)
            if any(e.cardinality == "ONE_TO_MANY" for e in path):
                one_to_many_targets.append(tbl)

        # Trap occurs whenever >= 2 distinct fact tables sit across 1:N edges,
        # OR when base_table itself is a 1:N fact table joining another 1:N fact table via a shared DIM.
        if len(one_to_many_targets) >= 2:
            return True, one_to_many_targets

        fact_tables = [t for t in sorted(required_tables) if self.table_roles.get(t) == "FACT"]
        if len(fact_tables) >= 2:
            return True, fact_tables
        return False, []

    def resolve_shared_conformed_dimension(self, fact_tables: List[str]) -> Optional[str]:
        """Find shared conformed dimension (e.g., `dim_corp_customer`) connecting multiple fact tables."""
        if not fact_tables:
            return None
        common_dims: Optional[Set[str]] = None
        for ft in fact_tables:
            neighbors = {
                e.right_table
                for e in self.adj.get(ft, [])
                if self.table_roles.get(e.right_table) == "DIM"
            }
            common_dims = neighbors if common_dims is None else (common_dims & neighbors)
        if not common_dims:
            return None
        # Prefer finest-grained entity dimension (dim_corp_customer over dim_org)
        if "dim_corp_customer" in common_dims:
            return "dim_corp_customer"
        return sorted(common_dims)[0]
