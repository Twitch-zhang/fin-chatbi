"""End-to-End Fin-ChatBI Orchestration Pipeline (v3).

Integrates:
  - Hybrid Semantic Hub, JoinGraph Anti-Fanout & Time-Intelligence Compiler
  - Standard JSON-RPC 2.0 MCP Server + Cross-Process Stdio Transport + Deferred Tool Loading
  - PTC (Programmatic Tool Calling) Dynamic Python Engine + Python AST Guard + Multi-Turn Feedback
  - ContextCleaner (Dirty History Cleaning, Sliding-Window Compaction, Column Schema Pruning, Result Offloading)
  - Full-Link Token Consumption, Saved-Token Accounting & Span Latency Observability
  - Recursive Zero-Trust SQL AST Guardrail & Durable SQLite Governance Store
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

from app.config import settings
from app.data.mock_warehouse import WarehouseExecutor, init_mock_warehouse
from app.engines.l1_api_engine import L1SemanticAPIEngine
from app.engines.l2_sql_engine import L2EnhancedSQLEngine
from app.engines.l3_agent_engine import L3DataAgentEngine
from app.engines.llm_client import LLMClient
from app.engines.ptc_engine import PTCSecurityError
from app.models import (
    AuditRecord,
    ChatRequest,
    ChatResponse,
    ContextCleaningCard,
    FeedbackRecord,
    ProvenanceCard,
    RouteLevel,
    TokenUsageCard,
)
from app.observability.context_cleaner import ContextCleaner
from app.observability.token_tracker import RequestTokenTracker
from app.observability.tracer import RequestTracer
from app.orchestration.cache import PermissionAwareSemanticCache
from app.orchestration.router import IntelligentRouter
from app.security.sql_guard import SQLSecurityError, SQLSecurityGuard
from app.semantic.compiler import SemanticSQLCompiler
from app.semantic.grounding import SemanticGrounder
from app.semantic.hub import SemanticHub
from app.semantic.join_graph import SemanticJoinGraph
from app.storage.persistence import MetadataStore


class FinChatBIPipeline:
    """Production-grade facade for enterprise financial intelligent data QA."""

    def __init__(
        self,
        db_path: Optional[Path] = None,
        meta_db_path: Optional[Path] = None,
        reseed: bool = False,
    ):
        self.db_path = db_path or settings.db_path
        if reseed or not self.db_path.exists():
            init_mock_warehouse(self.db_path)

        default_meta = self.db_path.parent / f"{self.db_path.stem}_meta.db"
        self.meta_store = MetadataStore(meta_db_path or default_meta)

        self.batch_id = settings.batch_id
        self.hub = SemanticHub()
        self.join_graph = SemanticJoinGraph()
        self.llm = LLMClient()
        self.grounder = SemanticGrounder(self.hub, llm_client=self.llm)
        self.compiler = SemanticSQLCompiler(self.hub, self.join_graph)
        self.guard = SQLSecurityGuard(self.hub)
        self.executor = WarehouseExecutor(self.db_path)

        self.l1_engine = L1SemanticAPIEngine(self.hub, self.compiler, self.guard, self.executor)
        self.l2_engine = L2EnhancedSQLEngine(self.hub, self.llm, self.guard, self.executor)
        self.l3_engine = L3DataAgentEngine(self.llm, self.guard, self.executor)

        self.router = IntelligentRouter()
        self.cache = PermissionAwareSemanticCache()

    @property
    def audit_logs(self) -> List[AuditRecord]:
        return self.meta_store.list_audits(limit=200)

    def get_observability_summary(self) -> Dict[str, Any]:
        return self.meta_store.get_observability_summary()

    def rotate_batch(self, new_batch_id: str) -> None:
        self.batch_id = new_batch_id

    def ask(self, req: ChatRequest) -> ChatResponse:
        t0 = time.perf_counter()
        tracer = RequestTracer()
        token_tracker = RequestTokenTracker()
        audit_id = f"AUD-{uuid.uuid4().hex[:10].upper()}"
        rls_orgs = self.hub.expand_org_ids(req.user.authorized_org_ids)

        # 0. Load & Clean Multi-Turn History (strip dirty/rejected/error turns + sliding-window compact!)
        raw_history = list(req.history)
        if not raw_history and req.session_id and req.session_id != "default-session":
            raw_history = self.meta_store.load_session_history(req.session_id)

        with tracer.span("context_history_cleaning") as sp_clean:
            effective_history, dropped_turns, compacted_turns, saved_hist_chars = (
                ContextCleaner.clean_conversation_history(raw_history, keep_recent_pairs=2)
            )
            sp_clean["dropped_dirty_turns"] = dropped_turns
            sp_clean["compacted_old_turns"] = compacted_turns
            token_tracker.add_saved_chars("history_cleaning", saved_hist_chars)

        # 1. Hybrid Semantic Grounding Span
        with tracer.span("semantic_grounding") as sp_g:
            grounded = self.grounder.ground(
                raw_query=req.query,
                history=effective_history,
                clarification_override=req.clarification_override,
            )
            token_tracker.record_llm_call(
                stage="nlu_rewrite_and_grounding",
                model_tier="small",
                prompt_text=f"Query:{req.query} HistoryLen:{len(effective_history)}",
                completion_text=grounded.rewritten_query,
            )
            sp_g["metrics"] = grounded.metrics
            sp_g["time_comparison"] = grounded.time_comparison
            sp_g["attribution_method"] = grounded.attribution_method

        # 2. Batch-Aware & RLS-Isolated Semantic Cache Span
        cache_key_text = grounded.rewritten_query
        if (
            not req.bypass_cache
            and not req.clarification_override
            and not effective_history
            and not grounded.ambiguities
        ):
            with tracer.span("semantic_cache_lookup") as sp_c:
                cached = self.cache.get(cache_key_text, self.batch_id, rls_orgs)
                sp_c["hit"] = cached is not None
            if cached is not None:
                resp, sim = cached
                elapsed = round((time.perf_counter() - t0) * 1000, 2)
                # Cache hit bypasses 100% of downstream LLM generation tokens!
                prev_tok = (
                    resp.provenance.token_usage.total_tokens
                    if (resp.provenance and resp.provenance.token_usage)
                    else 280
                )
                cache_tracker = RequestTokenTracker(saved_by_semantic_cache=max(prev_tok, 120))
                tok_card = TokenUsageCard(**cache_tracker.summary())  # type: ignore[arg-type]

                resp.audit_id = audit_id
                resp.route = RouteLevel.CACHE
                if resp.provenance:
                    resp.provenance.caliber_badge = "语义缓存命中"
                    resp.provenance.route_level = RouteLevel.CACHE
                    resp.provenance.latency_ms = elapsed
                    resp.provenance.spans = tracer.spans
                    resp.provenance.token_usage = tok_card
                    resp.provenance.applied_filters["cache_similarity"] = sim
                self._persist_turn_and_audit(
                    audit_id, req, grounded.rewritten_query, RouteLevel.CACHE, "success",
                    resp.provenance.executed_sqls if resp.provenance else [],
                    tracer.spans, len(resp.data), tok_card, None, elapsed, resp,
                )
                return resp

        # 3. Tiered Intelligent Routing Span
        with tracer.span("tiered_router") as sp_r:
            route = self.router.route(grounded)
            sp_r["route"] = route.value

        if route == RouteLevel.CLARIFICATION:
            elapsed = round((time.perf_counter() - t0) * 1000, 2)
            tok_card = TokenUsageCard(**token_tracker.summary())  # type: ignore[arg-type]
            resp = ChatResponse(
                status="need_clarification",
                route=RouteLevel.CLARIFICATION,
                answer="为确保金融统计口径零误差，请先确认以下口径选项后再执行查询：",
                clarifications=grounded.ambiguities,
                audit_id=audit_id,
                resolved_slots=grounded.model_dump(exclude={"ambiguities"}),
            )
            self._persist_turn_and_audit(
                audit_id, req, grounded.rewritten_query, route, "need_clarification",
                [], tracer.spans, 0, tok_card, None, elapsed, resp,
            )
            return resp

        if route == RouteLevel.REJECTED:
            elapsed = round((time.perf_counter() - t0) * 1000, 2)
            tok_card = TokenUsageCard(**token_tracker.summary())  # type: ignore[arg-type]
            available = "、".join(m.display_name for m in self.hub.metrics.values())
            resp = ChatResponse(
                status="rejected",
                route=RouteLevel.REJECTED,
                answer=(
                    f"抱歉，当前问题超出已治理的金融问数指标与专题宽表范围，系统已安全拒答以避免幻觉。\n"
                    f"当前支持的标准官方指标包括：{available}；亦支持高净值客群探索、PTC动态复合计算、LMDI量价归因、Adtributor根因与时序异动检测。"
                ),
                audit_id=audit_id,
            )
            self._persist_turn_and_audit(
                audit_id, req, grounded.rewritten_query, route, "rejected",
                [], tracer.spans, 0, tok_card, "OUT_OF_SCOPE", elapsed, resp,
            )
            return resp

        # 4. Execute Target Engine under Zero-Trust Guardrails
        try:
            fact_ok: Optional[bool] = None
            fact_notes: List[str] = []
            masked_cols: List[str] = []
            raw_sqls: List[str] = []
            pruned_cols = 0
            offloaded_rows = 0
            unloaded_mcp_tools = 0

            if route == RouteLevel.L1_API_SEMANTIC:
                with tracer.span("l1_mcp_semantic_engine") as sp_e:
                    l1_out = self.l1_engine.execute(grounded, req.user, token_tracker=token_tracker)
                    sp_e["multi_cte_anti_fanout"] = l1_out.is_multi_cte
                    sp_e["deferred_unloaded_tools"] = l1_out.deferred_unloaded_tools
                    sp_e["rows"] = len(l1_out.rows)
                answer, rows, chart = l1_out.answer, l1_out.rows, l1_out.chart
                raw_sqls, sqls, tool_calls = l1_out.raw_sqls, l1_out.safe_sqls, l1_out.tool_trace
                masked_cols = l1_out.masked_columns
                unloaded_mcp_tools = l1_out.deferred_unloaded_tools
                badge = "多表防扇出语义口径 (L1-MultiCTE)" if l1_out.is_multi_cte else "官方标准口径 (L1)"

            elif route == RouteLevel.L2_TEXT_TO_SQL:
                with tracer.span("l2_enhanced_sql_engine") as sp_e:
                    l2_out = self.l2_engine.execute(grounded, req.user, token_tracker=token_tracker)
                    sp_e["rows"] = len(l2_out.rows)
                    sp_e["pruned_columns"] = l2_out.pruned_columns_count
                    sp_e["offloaded_rows"] = l2_out.offloaded_rows_count
                answer, rows, chart = l2_out.answer, l2_out.rows, l2_out.chart
                raw_sqls, sqls, tool_calls = l2_out.raw_sqls, l2_out.safe_sqls, l2_out.trace_log
                masked_cols = l2_out.masked_columns
                pruned_cols = l2_out.pruned_columns_count
                offloaded_rows = l2_out.offloaded_rows_count
                badge = "灵活探索查询 (L2)"

            else:
                span_label = (
                    "l3_ptc_dynamic_engine"
                    if grounded.attribution_method == "PTC_DYNAMIC"
                    else "l3_stategraph_agent"
                )
                with tracer.span(span_label, method=grounded.attribution_method) as sp_e:
                    l3_out = self.l3_engine.execute(grounded, req.user, token_tracker=token_tracker)
                    sp_e["fact_check_passed"] = l3_out.fact_ok
                    sp_e["is_ptc"] = l3_out.is_ptc
                answer, rows, chart = l3_out.answer, l3_out.rows, l3_out.chart
                raw_sqls, sqls, tool_calls = l3_out.raw_sqls, l3_out.safe_sqls, l3_out.tool_trace
                fact_ok, fact_notes = l3_out.fact_ok, l3_out.fact_notes
                offloaded_rows = l3_out.offloaded_rows_count
                badge = "PTC动态程序化计算 (L3-PTC)" if l3_out.is_ptc else "智能归因分析 (L3-StateGraph)"

            elapsed = round((time.perf_counter() - t0) * 1000, 2)
            tok_card = TokenUsageCard(**token_tracker.summary())  # type: ignore[arg-type]
            clean_card = ContextCleaningCard(
                dropped_dirty_turns=dropped_turns,
                compacted_old_turns=compacted_turns,
                pruned_schema_columns=pruned_cols,
                offloaded_result_rows=offloaded_rows,
                deferred_unloaded_mcp_tools=unloaded_mcp_tools,
            )

            provenance = ProvenanceCard(
                caliber_badge=badge,  # type: ignore[arg-type]
                batch_id=self.batch_id,
                data_as_of=settings.latest_batch_date.isoformat(),
                route_level=route,
                matched_metrics=[
                    self.hub.metrics[m].display_name for m in grounded.metrics if m in self.hub.metrics
                ],
                applied_filters={
                    "time": grounded.time_label,
                    "time_comparison": grounded.time_comparison,
                    "orgs": grounded.org_names or ["按用户授权范围"],
                    "business_line": grounded.business_line or "ALL",
                    "deposit_scope": grounded.deposit_scope,
                    "extra_filters": grounded.extra_filters,
                },
                rls_org_scope=rls_orgs,
                masked_pii_columns=masked_cols,
                raw_generated_sqls=raw_sqls,
                executed_sqls=sqls,
                tool_calls=tool_calls,
                spans=tracer.spans,
                token_usage=tok_card,
                context_cleaning=clean_card,
                fact_check_passed=fact_ok,
                fact_check_notes=fact_notes,
                latency_ms=elapsed,
            )
            resp = ChatResponse(
                status="success",
                route=route,
                answer=answer,
                data=rows,
                chart=chart,
                provenance=provenance,
                audit_id=audit_id,
                resolved_slots=grounded.model_dump(exclude={"ambiguities"}),
            )

            if not effective_history and not req.clarification_override:
                self.cache.put(cache_key_text, self.batch_id, rls_orgs, resp)

            self._persist_turn_and_audit(
                audit_id, req, grounded.rewritten_query, route, "success",
                sqls, tracer.spans, len(rows), tok_card, None, elapsed, resp,
            )
            return resp

        except (SQLSecurityError, PTCSecurityError) as sec_err:
            elapsed = round((time.perf_counter() - t0) * 1000, 2)
            tok_card = TokenUsageCard(**token_tracker.summary())  # type: ignore[arg-type]
            guard_type = "Python AST 沙箱护栏" if isinstance(sec_err, PTCSecurityError) else "递归 SQL AST 护栏"
            resp = ChatResponse(
                status="rejected",
                route=RouteLevel.REJECTED,
                answer=f"【安全合规拦截】您的请求触发了代码级零信任{guard_type}，已被阻断：{sec_err}",
                audit_id=audit_id,
            )
            self._persist_turn_and_audit(
                audit_id, req, grounded.rewritten_query, RouteLevel.REJECTED, "blocked_security",
                [], tracer.spans, 0, tok_card, str(sec_err), elapsed, resp,
            )
            return resp

        except Exception as exc:
            elapsed = round((time.perf_counter() - t0) * 1000, 2)
            tok_card = TokenUsageCard(**token_tracker.summary())  # type: ignore[arg-type]
            resp = ChatResponse(
                status="error",
                route=route,
                answer=f"查询执行异常，已记录审计日志以便排查：{exc}",
                audit_id=audit_id,
            )
            self._persist_turn_and_audit(
                audit_id, req, grounded.rewritten_query, route, "error",
                [], tracer.spans, 0, tok_card, str(exc), elapsed, resp,
            )
            return resp

    def ask_stream(self, req: ChatRequest) -> Generator[Dict[str, Any], None, None]:
        yield {"event": "stage", "stage": "cleaning", "message": "正在清理无效上下文并进行混合语义对齐..."}
        grounded = self.grounder.ground(req.query, req.history, req.clarification_override)
        route = self.router.route(grounded)
        yield {
            "event": "stage",
            "stage": "routed",
            "route": route.value,
            "message": f"已完成智能分级路由 -> {route.value}，正在通过零信任 AST 护栏执行...",
        }
        result = self.ask(req)
        yield {"event": "final", "payload": result.model_dump()}

    def submit_feedback(self, fb: FeedbackRecord) -> Dict[str, Any]:
        orig = self.meta_store.get_audit_by_id(fb.audit_id)
        raw_q = orig.raw_query if orig else "unknown_query"
        review_status = "APPROVED" if (not fb.is_helpful and fb.corrected_sql and fb.auto_approve) else "PENDING"

        item_id = self.meta_store.enqueue_flywheel_item(
            audit_id=fb.audit_id,
            user_id=fb.user_id,
            raw_query=raw_q,
            root_cause=fb.root_cause,
            candidate_sql=fb.corrected_sql,
            comment=fb.comment,
            review_status=review_status,
        )

        ingested = False
        if review_status == "APPROVED" and fb.corrected_sql and orig:
            self.hub.add_golden_sql(orig.raw_query, fb.corrected_sql, tags=["flywheel", fb.root_cause or "fixed"])
            ingested = True

        return {
            "status": "recorded",
            "flywheel_item_id": item_id,
            "review_status": review_status,
            "audit_id": fb.audit_id,
            "flywheel_golden_sql_ingested": ingested,
            "total_golden_sqls": len(self.hub.golden_sqls),
        }

    def approve_flywheel(self, item_id: str) -> Dict[str, Any]:
        approved = self.meta_store.approve_flywheel_item(item_id)
        if not approved:
            raise KeyError(f"Flywheel item not found: {item_id}")
        if approved.get("candidate_sql"):
            self.hub.add_golden_sql(
                approved["raw_query"],
                approved["candidate_sql"],
                tags=["flywheel_approved", approved.get("root_cause") or "reviewed"],
            )
        return {"status": "approved", "item": approved, "total_golden_sqls": len(self.hub.golden_sqls)}

    def _persist_turn_and_audit(
        self,
        audit_id: str,
        req: ChatRequest,
        rewritten: str,
        route: RouteLevel,
        status: str,
        sqls: List[str],
        spans: List[Any],
        row_count: int,
        tok_card: TokenUsageCard,
        blocked_reason: Optional[str],
        latency_ms: float,
        resp: ChatResponse,
    ) -> None:
        # Persist ALL turns (including rejected/clarification) so ContextCleaner can scrub dirty turns on reload!
        if req.session_id and req.session_id != "default-session":
            self.meta_store.append_turn(req.session_id, "user", req.query)
            self.meta_store.append_turn(
                req.session_id,
                "assistant",
                resp.answer,
                resolved_slots=resp.resolved_slots if status == "success" else None,
            )

        self.meta_store.save_audit(
            AuditRecord(
                audit_id=audit_id,
                session_id=req.session_id,
                user_id=req.user.user_id,
                role=req.user.role,
                raw_query=req.query,
                rewritten_query=rewritten,
                route=route,
                status=status,
                executed_sqls=sqls,
                spans=spans,
                row_count=row_count,
                total_tokens=tok_card.total_tokens,
                saved_tokens=tok_card.saved_tokens,
                token_saving_pct=tok_card.token_saving_pct,
                blocked_reason=blocked_reason,
                latency_ms=latency_ms,
            )
        )
