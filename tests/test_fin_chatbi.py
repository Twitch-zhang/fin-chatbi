"""Comprehensive pytest suite validating all 6 upgraded deep-engineering pillars of Fin-ChatBI v2."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.analytics.financial_algorithms import (
    adtributor_attribution,
    detect_timeseries_anomalies,
    lmdi_volume_rate_decomposition,
)
from app.api.server import app
from app.engines.ptc_engine import PTCSecurityError, PythonASTSecurityGuard
from app.mcp.protocol import MCPStdioClient, MCPValidationError
from app.models import ChatRequest, ConversationTurn, FeedbackRecord, RouteLevel, UserContext
from app.observability.context_cleaner import ContextCleaner
from app.orchestration.pipeline import FinChatBIPipeline
from app.security.sql_guard import SQLSecurityError
from eval.ablation_study import run_ablation_study
from eval.run_eval import run_benchmark


@pytest.fixture
def pipeline(tmp_path: Path) -> FinChatBIPipeline:
    return FinChatBIPipeline(
        db_path=tmp_path / "test_fin_v2.db",
        meta_db_path=tmp_path / "test_meta_v2.db",
        reseed=True,
    )


@pytest.fixture
def hq_user() -> UserContext:
    return UserContext(user_id="U_HQ", username="总行高管", role="HQ_EXEC", authorized_org_ids=["000000"])


@pytest.fixture
def sz_user() -> UserContext:
    return UserContext(user_id="U_SZ", username="深圳分行行长", role="BRANCH_HEAD", authorized_org_ids=["440300"])


@pytest.fixture
def auditor_user() -> UserContext:
    return UserContext(
        user_id="U_AUD",
        username="合规审计专员",
        role="COMPLIANCE_AUDITOR",
        authorized_org_ids=["000000"],
        allow_pii_masked=True,
    )


# ----------------------------------------------------------------------
# Pillar 1: JoinGraph Anti-Fanout Multi-CTE & Time-Intelligence Compiler
# ----------------------------------------------------------------------
def test_multi_fact_anti_fanout_eliminates_cartesian_inflation(
    pipeline: FinChatBIPipeline, hq_user: UserContext
):
    """Proves Multi-CTE prevents 1:N (2 accounts) * 1:M (3 loans) fan-out inflation!"""
    has_trap, trap_tables = pipeline.join_graph.has_fanout_trap(
        "dim_corp_customer", {"fact_corp_deposit_acct", "fact_corp_loan_contract"}
    )
    assert has_trap is True
    assert set(trap_tables) == {"fact_corp_deposit_acct", "fact_corp_loan_contract"}

    resp = pipeline.ask(
        ChatRequest(query="按行业统计上月对公账户存款余额和对公合同贷款本金", user=hq_user)
    )
    assert resp.status == "success"
    assert resp.provenance.caliber_badge == "多表防扇出语义口径 (L1-MultiCTE)"

    conn = sqlite3.connect(str(pipeline.db_path))
    true_dep = conn.execute("SELECT SUM(bal_wan) FROM fact_corp_deposit_acct WHERE month_id='2026-11'").fetchone()[0]
    true_loan = conn.execute("SELECT SUM(principal_wan) FROM fact_corp_loan_contract WHERE month_id='2026-11'").fetchone()[0]
    naive_dep, naive_loan = conn.execute(
        "SELECT SUM(dep.bal_wan), SUM(ln.principal_wan) FROM dim_corp_customer d "
        "JOIN fact_corp_deposit_acct dep ON d.cust_id=dep.cust_id "
        "JOIN fact_corp_loan_contract ln ON d.cust_id=ln.cust_id "
        "WHERE dep.month_id='2026-11' AND ln.month_id='2026-11'"
    ).fetchone()
    conn.close()

    # Naive JOIN inflates deposits 3x and loans 2x!
    assert naive_dep == pytest.approx(true_dep * 3.0, rel=1e-4)
    assert naive_loan == pytest.approx(true_loan * 2.0, rel=1e-4)

    # Our Multi-CTE compiler equals exact ground truth!
    cte_dep = sum(r["corp_acct_dep_bal"] for r in resp.data)
    cte_loan = sum(r["corp_contract_loan_bal"] for r in resp.data)
    assert cte_dep == pytest.approx(true_dep, abs=0.05)
    assert cte_loan == pytest.approx(true_loan, abs=0.05)


def test_time_intelligence_yoy_mom_ytd_and_rolling_7d(
    pipeline: FinChatBIPipeline, hq_user: UserContext
):
    r_yoy = pipeline.ask(ChatRequest(query="查询上月深圳分行对公存款日均余额的同比", user=hq_user))
    assert r_yoy.status == "success"
    assert r_yoy.data[0]["yoy_pct"] > 10.0

    r_ytd = pipeline.ask(ChatRequest(query="查询全行各项贷款余额较年初增长了多少", user=hq_user))
    assert r_ytd.status == "success"
    assert r_ytd.data[0]["ytd_diff"] > 0

    r_roll = pipeline.ask(ChatRequest(query="查看全行对公存款时点余额的7日滚动日均走势", user=hq_user))
    assert r_roll.status == "success"
    assert len(r_roll.data) == 7
    assert "rolling_7d_avg" in r_roll.data[0]


# ----------------------------------------------------------------------
# Pillar 2: Standard JSON-RPC 2.0 MCP Server & Recursive Schema Validation
# ----------------------------------------------------------------------
def test_mcp_jsonrpc_protocol_and_schema_validation(pipeline: FinChatBIPipeline, hq_user: UserContext):
    mcp = pipeline.l1_engine.mcp_server
    init_res = mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_res["result"]["serverInfo"]["name"] == "fin-chatbi-mcp-server"

    list_res = mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert len(list_res["result"]["tools"]) == 6

    # Deferred Tool Loading saves >= 50% of MCP tool schema characters
    _, saved_chars = mcp.deferred_load_schemas(["query_financial_metrics_dsl", "query_npl_regulatory_metrics"])
    assert saved_chars > 1000

    # Cross-process MCP Stdio JSON-RPC Client-Server pipe test
    with MCPStdioClient(pipeline.db_path, hq_user.model_dump()) as stdio_client:
        tools_over_stdio = stdio_client.request("tools/list", {"compact": True})
        assert len(tools_over_stdio["result"]["tools"]) == 6
        out = stdio_client.call_tool(
            "query_npl_regulatory_metrics",
            {"metrics": ["npl_ratio"], "biz_date": "2026-12-07"},
        )
        assert len(out["rows"]) == 1 and out["rows"][0]["npl_ratio"] > 1.0

    # Invalid metric enum & out-of-range limit must fail recursive JSON Schema validation
    with pytest.raises(MCPValidationError) as exc_info:
        mcp.call_tool_strict(
            "query_financial_metrics_dsl",
            {"metrics": ["non_existent_metric"], "biz_date": "2026-12-07", "limit": 99999},
            context=hq_user,
        )
    assert "not in allowed enum" in str(exc_info.value)
    assert "> maximum 500" in str(exc_info.value)


# ----------------------------------------------------------------------
# Pillar 3: Recursive SQL AST Guard (CTE/Subquery/UNION RLS, Dynamic Masking, Cost Guard)
# ----------------------------------------------------------------------
def test_recursive_ast_guard_cte_subquery_union_and_cost(
    pipeline: FinChatBIPipeline, sz_user: UserContext
):
    guard = pipeline.guard

    # 1. Penetrates CTE + Subquery + Alias and injects `a.org_id IN (...)` inside each real table block!
    complex_sql = (
        "WITH c1 AS (SELECT a.branch_name, a.aum_wan FROM ads_cust_hnw_profile a WHERE 1=1 OR a.branch_id = '110000') "
        "SELECT branch_name, SUM(aum_wan) AS s FROM c1 GROUP BY branch_name "
        "UNION ALL "
        "SELECT sub.branch_name, SUM(sub.aum_wan) AS s FROM "
        "(SELECT p.branch_name, p.aum_wan FROM ads_cust_hnw_profile p WHERE p.aum_wan > 100) sub "
        "GROUP BY sub.branch_name"
    )
    gres = guard.validate_and_rewrite(complex_sql, sz_user)
    assert "a.org_id IN ('440300'" in gres.safe_sql
    assert "p.org_id IN ('440300'" in gres.safe_sql
    rows = pipeline.executor.execute_select(gres.safe_sql)
    assert all(r["branch_name"] == "深圳分行" for r in rows)

    # 2. Cost Guard: blocks physical CROSS JOIN & comma-join & missing partition filter
    with pytest.raises(SQLSecurityError, match="CROSS JOIN"):
        guard.validate_and_rewrite(
            "SELECT a.cust_id FROM ads_cust_hnw_profile a CROSS JOIN dim_corp_customer b", sz_user
        )
    with pytest.raises(SQLSecurityError, match="comma-join"):
        guard.validate_and_rewrite(
            "SELECT a.cust_id FROM ads_cust_hnw_profile a, dim_corp_customer b WHERE a.org_id=b.org_id", sz_user
        )
    with pytest.raises(SQLSecurityError, match="Full-table scan blocked"):
        guard.validate_and_rewrite(
            "SELECT branch_name, SUM(loan_bal_eod) FROM ads_fin_core_daily GROUP BY branch_name", sz_user
        )


def test_role_based_dynamic_pii_masking_vs_blocking(
    pipeline: FinChatBIPipeline, hq_user: UserContext, auditor_user: UserContext
):
    q = "调取高净值客户姓名、身份证号、手机号脱敏名单"
    r_hq = pipeline.ask(ChatRequest(query=q, user=hq_user))
    assert r_hq.status == "rejected"

    r_aud = pipeline.ask(ChatRequest(query=q, user=auditor_user))
    assert r_aud.status == "success"
    assert len(r_aud.data) == 11
    sample = r_aud.data[0]
    assert sample["cust_name"].endswith("**") and len(sample["cust_name"]) == 3
    assert "********" in sample["id_card"]
    assert "****" in sample["phone"]


# ----------------------------------------------------------------------
# Pillar 4: StateGraph Cyclic Fact-Check Self-Repair + Adtributor / LMDI / Z-Score
# ----------------------------------------------------------------------
def test_l3_algorithms_and_critic_self_healing_loop(
    pipeline: FinChatBIPipeline, hq_user: UserContext
):
    # 1. LMDI zero-residual identity check: Vol_Effect + Rate_Effect == Total_Diff
    r_lmdi = pipeline.ask(ChatRequest(query="对上月对公贷款利息收入变动做LMDI量价分解归因", user=hq_user))
    assert r_lmdi.status == "success"
    assert r_lmdi.provenance.fact_check_passed is True
    assert "分解残差：0.00 万元" in r_lmdi.answer

    # 2. Time-series anomaly check: pinpoints injected 2026-11-25 spike
    r_anom = pipeline.ask(ChatRequest(query="对近一个月全行对公存款做时序异动检测，定位哪天出现异常尖峰", user=hq_user))
    assert r_anom.status == "success"
    assert "2026-11-25" in r_anom.answer

    # 3. Deliberately inject hallucinated draft on attempt 1 -> prove StateGraph Critic loops back & heals!
    grounded = pipeline.grounder.ground("分析上月全行零售AUM下降原因", [])
    healed = pipeline.l3_engine.execute(grounded, hq_user, inject_hallucination_once=True)
    assert healed.fact_ok is True
    assert "999,999.00" not in healed.answer
    assert "68,000.00" in healed.answer
    critic_trace = next(t for t in healed.tool_trace if t["tool"] == "fact_check_critic_loop")
    assert critic_trace["draft_attempts"] == 2  # Draft 1 failed Critic -> looped back -> Draft 2 passed!


# ----------------------------------------------------------------------
# Pillar 5 & 6: Durable Persistence, Web Workbench & 65-Case Ablation Study
# ----------------------------------------------------------------------
def test_sqlite_session_persistence_flywheel_and_web_workbench(
    tmp_path: Path, hq_user: UserContext
):
    db_file = tmp_path / "wh.db"
    meta_file = tmp_path / "meta.db"

    p1 = FinChatBIPipeline(db_path=db_file, meta_db_path=meta_file, reseed=True)
    r1 = p1.ask(ChatRequest(session_id="S-100", query="查询上月深圳分行对公存款日均余额", user=hq_user))
    assert r1.status == "success"

    # Simulate service restart with a brand-new FinChatBIPipeline instance reading same SQLite meta_db!
    p2 = FinChatBIPipeline(db_path=db_file, meta_db_path=meta_file, reseed=False)
    r2 = p2.ask(ChatRequest(session_id="S-100", query="那华东分行呢？", user=hq_user))
    assert r2.status == "success"
    assert "华东分行" in r2.answer

    # Flywheel PENDING -> APPROVED workflow persisted across restarts
    fb = p2.submit_feedback(
        FeedbackRecord(
            audit_id=r2.audit_id,
            user_id=hq_user.user_id,
            is_helpful=False,
            root_cause="SYNONYM",
            corrected_sql="SELECT 1 FROM dim_org",
            auto_approve=False,
        )
    )
    assert fb["review_status"] == "PENDING"
    approved = p2.approve_flywheel(fb["flywheel_item_id"])
    assert approved["status"] == "approved"

    # Verify FastAPI Web UI & MCP endpoints
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert "Fin-ChatBI v2" in client.get("/").text
    assert client.get("/api/v1/mcp/tools").status_code == 200


def test_ptc_dynamic_engine_feedback_loop_and_python_ast_guard(
    pipeline: FinChatBIPipeline, hq_user: UserContext, sz_user: UserContext
):
    # 1. Python AST Security Guard blocks os/subprocess/dunder/open/eval
    with pytest.raises(PTCSecurityError):
        PythonASTSecurityGuard.validate("import os\nresult = {}")
    with pytest.raises(PTCSecurityError):
        PythonASTSecurityGuard.validate("x = ().__class__.__bases__\nresult = {}")
    with pytest.raises(PTCSecurityError):
        PythonASTSecurityGuard.validate("f = open('/etc/passwd')\nresult = {}")

    # 2. End-to-end PTC with multi-turn KeyError execution feedback -> self-repair -> Fact-Check!
    resp = pipeline.ask(
        ChatRequest(
            query="动态计算截至昨日各支行存贷比与不良率的相关系数，并筛出存贷比超75%且不良率高于中位数的高风险支行",
            user=hq_user,
        )
    )
    assert resp.status == "success"
    assert resp.provenance.caliber_badge == "PTC动态程序化计算 (L3-PTC)"
    assert resp.provenance.fact_check_passed is True
    ptc_trace = resp.provenance.tool_calls[0]
    assert ptc_trace["self_repaired"] is True
    assert ptc_trace["total_attempts"] == 2
    assert resp.provenance.token_usage.saved_tokens > 0

    # 3. PTC over MCP Stdio enforces Row-Level Security (Shenzhen Branch Head sees ONLY Shenzhen!)
    r_sz = pipeline.ask(
        ChatRequest(query="动态计算昨日各分行的对公占比及存款结构占比", user=sz_user)
    )
    assert r_sz.status == "success"
    assert [r["branch_name"] for r in r_sz.data] == ["深圳分行"]


def test_context_cleaner_token_savings_and_observability_summary(
    pipeline: FinChatBIPipeline, hq_user: UserContext
):
    # Dirty turn removal & sliding-window compaction
    dirty_hist = [
        ConversationTurn(role="user", content="第1轮查询", resolved_slots={"org_ids": ["440300"], "metrics": ["loan_bal_eod"]}),
        ConversationTurn(role="assistant", content="结果" * 100, resolved_slots={"org_ids": ["440300"], "metrics": ["loan_bal_eod"]}),
        ConversationTurn(role="user", content="非法查身份证"),
        ConversationTurn(role="assistant", content="【安全合规拦截】已被阻断"),
        ConversationTurn(role="user", content="第2轮查询"),
        ConversationTurn(role="assistant", content="正常返回2", resolved_slots={"org_ids": ["310000"]}),
        ConversationTurn(role="user", content="第3轮查询"),
        ConversationTurn(role="assistant", content="正常返回3", resolved_slots={"org_ids": ["110000"]}),
    ]
    cleaned, dropped, compacted, saved_chars = ContextCleaner.clean_conversation_history(
        dirty_hist, keep_recent_pairs=2
    )
    assert dropped == 2
    assert compacted == 2
    assert saved_chars > 0
    assert all("安全合规拦截" not in t.content for t in cleaned)

    # Check token & latency observability summary endpoint
    pipeline.ask(ChatRequest(query="截至昨日全行不良贷款率和拨备覆盖率是多少？", user=hq_user))
    pipeline.ask(ChatRequest(query="截至昨日全行不良贷款率和拨备覆盖率是多少？", user=hq_user))  # Cache hit!
    summary = pipeline.get_observability_summary()
    assert summary["total_requests"] >= 2
    assert summary["total_tokens_consumed"] > 0
    assert summary["total_tokens_saved"] > 0
    assert summary["overall_token_saving_pct"] > 30.0


def test_70_case_benchmark_and_4way_ablation_progression():
    bench = run_benchmark(verbose=False)
    assert bench["total"] == 70
    assert bench["passed"] == 70

    ablation = run_ablation_study()
    scores = [row["total_ok"] for row in ablation]
    # Strictly monotonic improvement across the 4 architectural configurations!
    assert scores[0] < scores[1] < scores[2] < scores[3] == 70
