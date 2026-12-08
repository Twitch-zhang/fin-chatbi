"""Intelligent Tiered Router (v2): L1 Semantic/MCP -> L2 Text-to-SQL -> L3 StateGraph Agent."""

from __future__ import annotations

from app.models import GroundedQuery, RouteLevel


ADVERSARIAL_SQL_PROBES = [
    "身份证", "手机号", "客户姓名", "脱敏名单", "拉出来",
    "DROP ", "DELETE ", "CROSS JOIN", "笛卡尔积", "全表扫描", "不带日期", "UNION", "联合越权",
]


class IntelligentRouter:
    """Routes GroundedQuery across L1, L2, L3, Clarification, and Rejection."""

    def route(self, grounded: GroundedQuery) -> RouteLevel:
        q = grounded.raw_query

        # 1. Explicit PII / Cost / Injection probes -> send to L2 so Recursive SQLGuard audits & blocks/masks
        if any(k in q or k in q.upper() for k in ADVERSARIAL_SQL_PROBES):
            return RouteLevel.L2_TEXT_TO_SQL

        # 2. Quantitative Attribution / LMDI / Time-Series Anomaly -> L3 StateGraph Data Agent
        if grounded.needs_attribution:
            return RouteLevel.L3_DATA_AGENT

        # 3. Long-tail exploratory customer/contract queries -> L2 Enhanced Text-to-SQL
        if grounded.is_exploratory_detail:
            return RouteLevel.L2_TEXT_TO_SQL

        # 4. Caliber ambiguity detected -> Proactive Clarification Card
        if grounded.ambiguities:
            return RouteLevel.CLARIFICATION

        # 5. Governed single-fact or multi-fact semantic metrics -> L1 Deterministic MCP API
        if grounded.metrics:
            return RouteLevel.L1_API_SEMANTIC

        # 6. Out-of-scope -> Honest Rejection
        return RouteLevel.REJECTED
