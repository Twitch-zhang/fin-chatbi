"""Core Pydantic data contracts across all layers of Enterprise Fin-ChatBI v3."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class RouteLevel(str, Enum):
    CACHE = "CACHE"
    L1_API_SEMANTIC = "L1_API_SEMANTIC"
    L2_TEXT_TO_SQL = "L2_TEXT_TO_SQL"
    L3_DATA_AGENT = "L3_DATA_AGENT"
    CLARIFICATION = "CLARIFICATION"
    REJECTED = "REJECTED"


class UserContext(BaseModel):
    """Authenticated user identity injected by SSO gateway (never trusted from prompt)."""

    user_id: str
    username: str
    role: Literal["HQ_EXEC", "BRANCH_HEAD", "SUBBRANCH_MGR", "RISK_ANALYST", "COMPLIANCE_AUDITOR"]
    authorized_org_ids: List[str] = Field(
        description="Org IDs user is permitted to access (Row-Level Security scope)."
    )
    allow_pii_masked: bool = Field(
        default=False,
        description="When True (e.g. COMPLIANCE_AUDITOR), SQL AST Guard rewrites PII columns into masked expressions.",
    )


class ConversationTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    resolved_slots: Optional[Dict[str, Any]] = None


class ChatRequest(BaseModel):
    session_id: str = "default-session"
    query: str
    user: UserContext
    history: List[ConversationTurn] = Field(default_factory=list)
    clarification_override: Optional[Dict[str, Any]] = Field(default=None)
    bypass_cache: bool = False


class ClarificationOption(BaseModel):
    slot_name: str
    question: str
    options: List[Dict[str, str]]
    default_value: Optional[str] = None


class GroundedQuery(BaseModel):
    """Normalized, entity-grounded representation produced by hybrid NLU + Semantic Grounder."""

    raw_query: str
    rewritten_query: str
    nlu_source: Literal["llm_structured", "hybrid_semantic"] = "hybrid_semantic"
    metrics: List[str] = Field(default_factory=list)
    dimensions: List[str] = Field(default_factory=list)
    org_ids: List[str] = Field(default_factory=list)
    org_names: List[str] = Field(default_factory=list)
    business_line: Optional[str] = None
    currency: str = "CNY"
    metric_caliber: Optional[str] = None
    deposit_scope: Optional[str] = None
    time_comparison: Literal["NONE", "MOM", "YOY", "YTD", "ROLLING_7D"] = "NONE"
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    compare_start_date: Optional[str] = None
    compare_end_date: Optional[str] = None
    time_label: Optional[str] = None
    top_n: Optional[int] = None
    sort_order: Literal["DESC", "ASC"] = "DESC"
    extra_filters: Dict[str, Any] = Field(default_factory=dict)
    needs_attribution: bool = False
    attribution_method: Literal[
        "ADTRIBUTOR", "LMDI_VOLUME_RATE", "TIMESERIES_ANOMALY", "PTC_DYNAMIC"
    ] = "ADTRIBUTOR"
    is_exploratory_detail: bool = False
    ambiguities: List[ClarificationOption] = Field(default_factory=list)
    grounding_confidence: float = 1.0


class SpanRecord(BaseModel):
    """OpenTelemetry-style execution span for full-link latency & cost observability."""

    span_name: str
    duration_ms: float
    status: Literal["ok", "error"] = "ok"
    attributes: Dict[str, Any] = Field(default_factory=dict)


class TokenUsageCard(BaseModel):
    """Per-request LLM token consumption, model-tier split & Context-Engineering savings ledger."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0
    small_model_tokens: int = 0
    large_model_tokens: int = 0
    saved_tokens: int = 0
    token_saving_pct: float = 0.0
    estimated_cost_cny: float = 0.0
    savings_breakdown: Dict[str, int] = Field(default_factory=dict)


class ContextCleaningCard(BaseModel):
    """Quantifies noisy/invalid context removed before hitting downstream LLM prompts."""

    dropped_dirty_turns: int = 0
    compacted_old_turns: int = 0
    pruned_schema_columns: int = 0
    offloaded_result_rows: int = 0
    deferred_unloaded_mcp_tools: int = 0


class ProvenanceCard(BaseModel):
    """White-box provenance card displayed alongside every answer for business trust."""

    caliber_badge: Literal[
        "官方标准口径 (L1)",
        "多表防扇出语义口径 (L1-MultiCTE)",
        "灵活探索查询 (L2)",
        "智能归因分析 (L3-StateGraph)",
        "PTC动态程序化计算 (L3-PTC)",
        "语义缓存命中",
    ]
    batch_id: str
    data_as_of: str
    route_level: RouteLevel
    matched_metrics: List[str] = Field(default_factory=list)
    applied_filters: Dict[str, Any] = Field(default_factory=dict)
    rls_org_scope: List[str] = Field(default_factory=list)
    masked_pii_columns: List[str] = Field(default_factory=list)
    raw_generated_sqls: List[str] = Field(default_factory=list)
    executed_sqls: List[str] = Field(default_factory=list)
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list)
    spans: List[SpanRecord] = Field(default_factory=list)
    token_usage: Optional[TokenUsageCard] = None
    context_cleaning: Optional[ContextCleaningCard] = None
    fact_check_passed: Optional[bool] = None
    fact_check_notes: List[str] = Field(default_factory=list)
    latency_ms: float = 0.0


class ChartSpec(BaseModel):
    chart_type: Literal["kpi", "bar", "line", "table", "waterfall"]
    title: str
    x_field: Optional[str] = None
    y_fields: List[str] = Field(default_factory=list)
    series_data: List[Dict[str, Any]] = Field(default_factory=list)


class ChatResponse(BaseModel):
    status: Literal["success", "need_clarification", "rejected", "error"]
    route: RouteLevel
    answer: str
    data: List[Dict[str, Any]] = Field(default_factory=list)
    chart: Optional[ChartSpec] = None
    clarifications: List[ClarificationOption] = Field(default_factory=list)
    provenance: Optional[ProvenanceCard] = None
    audit_id: Optional[str] = None
    resolved_slots: Dict[str, Any] = Field(default_factory=dict)


class AuditRecord(BaseModel):
    audit_id: str
    session_id: str = "default-session"
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    user_id: str
    role: str
    raw_query: str
    rewritten_query: str
    route: RouteLevel
    status: str
    executed_sqls: List[str] = Field(default_factory=list)
    spans: List[SpanRecord] = Field(default_factory=list)
    row_count: int = 0
    total_tokens: int = 0
    saved_tokens: int = 0
    token_saving_pct: float = 0.0
    blocked_reason: Optional[str] = None
    latency_ms: float = 0.0


class FeedbackRecord(BaseModel):
    audit_id: str
    user_id: str
    is_helpful: bool
    root_cause: Optional[str] = None
    corrected_sql: Optional[str] = None
    auto_approve: bool = True
    comment: Optional[str] = None
