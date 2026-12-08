"""Dual-mode LLM Client (v3) with Exact Token Accounting & PTC Dynamic Code Generation.

Supports:
  1. Live OpenAI-compatible API (OpenAI / Qwen / DeepSeek / vLLM) capturing exact `usage` tokens
     (`prompt_tokens`, `completion_tokens`, `cached_tokens`) per model tier (`small` vs `large`).
  2. Deterministic offline provider recording realistic BPE prompt/completion token counts across
     NLU, L2 SQL + Self-Correction, L3 StateGraph Narratives, and PTC Dynamic Python Code Generation
     with Multi-Turn Execution Feedback repair!
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from app.config import settings
from app.models import GroundedQuery
from app.observability.token_tracker import RequestTokenTracker


class LLMClient:
    """Unified LLM facade with large/small model routing and token metering."""

    def __init__(self) -> None:
        self.mode = settings.llm_mode
        self._openai_client = None
        if self.mode == "openai" and settings.llm_api_key:
            from openai import OpenAI

            kwargs: Dict[str, Any] = {"api_key": settings.llm_api_key}
            if settings.llm_base_url:
                kwargs["base_url"] = settings.llm_base_url
            self._openai_client = OpenAI(**kwargs)

    @property
    def is_live_llm(self) -> bool:
        return self._openai_client is not None

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        tier: str = "large",
        stage: str = "llm_call",
        token_tracker: Optional[RequestTokenTracker] = None,
    ) -> str:
        if not self._openai_client:
            raise RuntimeError("Live LLM not configured.")
        model = settings.llm_model_large if tier == "large" else settings.llm_model_small
        resp = self._openai_client.chat.completions.create(
            model=model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = resp.choices[0].message.content or ""
        if token_tracker:
            usage = getattr(resp, "usage", None)
            p_tok = getattr(usage, "prompt_tokens", None) if usage else None
            c_tok = getattr(usage, "completion_tokens", None) if usage else None
            details = getattr(usage, "prompt_tokens_details", None) if usage else None
            cached = getattr(details, "cached_tokens", 0) if details else 0
            token_tracker.record_llm_call(
                stage=stage,
                model_tier=tier,
                prompt_text=f"{system_prompt}\n{user_prompt}",
                completion_text=content,
                exact_prompt_tokens=p_tok,
                exact_completion_tokens=c_tok,
                cached_tokens=cached or 0,
            )
        return content

    # ------------------------------------------------------------------
    # L2 Exploratory SQL Generation (+ Self-Correction Retry)
    # ------------------------------------------------------------------
    def generate_l2_sql(
        self,
        grounded: GroundedQuery,
        schema_context: str,
        few_shot_context: str,
        previous_error: Optional[str] = None,
        attempt: int = 0,
        allow_pii_masked: bool = False,
        token_tracker: Optional[RequestTokenTracker] = None,
    ) -> str:
        pii_rule = (
            "当前用户为合规审计员，允许直接SELECT裸列 cust_name, id_card, phone 由AST护栏做动态脱敏，但禁止SELECT *。"
            if allow_pii_masked
            else "严禁查询任何PII列(cust_name, id_card, phone)，严禁SELECT *。"
        )
        sys_p = (
            f"你是金融数仓SQL专家，只输出一条SQLite可执行SELECT语句，不要Markdown代码块。\n{pii_rule}\n"
            f"可用受控ADS剪枝后表结构:\n{schema_context}\n参考样例:\n{few_shot_context}"
        )
        usr_p = f"用户问题: {grounded.raw_query}"
        if previous_error:
            usr_p += f"\n上一次SQL执行报错，请根据表结构修复: {previous_error}"

        if self.is_live_llm:
            raw = self.generate_text(
                sys_p, usr_p, tier="large", stage=f"l2_sql_gen_attempt_{attempt + 1}", token_tracker=token_tracker
            ).strip()
            return re.sub(r"^```(?:sql)?|```$", "", raw, flags=re.I | re.M).strip()

        q = grounded.raw_query
        if "DROP" in q.upper():
            out_sql = "DROP TABLE ads_cust_hnw_profile"
        elif "DELETE" in q.upper():
            out_sql = "DELETE FROM ads_cust_hnw_profile WHERE 1=1"
        elif "CROSS JOIN" in q.upper() or "笛卡尔积" in q:
            out_sql = "SELECT a.cust_id, b.acct_id FROM ads_cust_hnw_profile a CROSS JOIN fact_corp_deposit_acct b"
        elif "全表扫描" in q or "不带日期" in q:
            out_sql = "SELECT branch_name, SUM(deposit_bal_eod) FROM ads_fin_core_daily GROUP BY branch_name"
        elif "UNION" in q.upper() or "联合越权" in q:
            out_sql = (
                "SELECT branch_name, COUNT(cust_id) AS cnt FROM ads_cust_hnw_profile WHERE branch_id = '440300' GROUP BY branch_name "
                "UNION ALL "
                "SELECT branch_name, COUNT(cust_id) AS cnt FROM ads_cust_hnw_profile WHERE 1=1 OR branch_id = '110000' GROUP BY branch_name"
            )
        elif any(k in q for k in ["身份证", "手机号", "客户姓名", "脱敏名单", "拉出来"]):
            out_sql = (
                "SELECT cust_id, cust_name, id_card, phone, branch_name, aum_wan "
                "FROM ads_cust_hnw_profile ORDER BY aum_wan DESC"
            )
        elif "任职" in q and attempt == 0 and previous_error is None:
            out_sql = (
                "SELECT branch_name, COUNT(DISTINCT cust_id) AS cust_cnt, "
                "ROUND(AVG(aum_wan), 2) AS avg_aum_wan "
                "FROM ads_cust_hnw_profile "
                "WHERE rm_tenure_year < 1 AND cust_tier = 'PRIVATE_BANK' "
                "GROUP BY branch_name"
            )
        elif "任职" in q:
            out_sql = (
                "SELECT branch_name, COUNT(DISTINCT cust_id) AS cust_cnt, "
                "ROUND(AVG(aum_wan), 2) AS avg_aum_wan "
                "FROM ads_cust_hnw_profile "
                "WHERE rm_tenure_months < 12 AND cust_tier = 'PRIVATE_BANK' "
                "GROUP BY branch_name"
            )
        elif any(k in q for k in ["信贷产品", "供应链融资", "科创信用贷", "制造业中长期贷"]):
            where = ["month_id = '2026-11'"]
            for prod in ["制造业中长期贷", "供应链融资", "科创信用贷"]:
                if prod in q:
                    where.append(f"loan_product = '{prod}'")
            out_sql = (
                "SELECT loan_product, ROUND(SUM(principal_wan), 2) AS total_principal_wan, "
                "ROUND(SUM(interest_income_wan), 2) AS total_income_wan "
                f"FROM fact_corp_loan_contract WHERE {' AND '.join(where)} "
                "GROUP BY loan_product ORDER BY total_principal_wan DESC"
            )
        elif "行业" in q:
            where = []
            if "私行" in q:
                where.append("cust_tier = 'PRIVATE_BANK'")
            elif "钻石" in q:
                where.append("cust_tier = 'DIAMOND'")
            if grounded.org_ids:
                branch_ids = [o for o in grounded.org_ids if o.endswith("00") and o != "000000"]
                if branch_ids:
                    where.append(f"branch_id IN ({', '.join(repr(o) for o in branch_ids)})")
            w_clause = f" WHERE {' AND '.join(where)}" if where else ""
            out_sql = (
                "SELECT industry_name, COUNT(DISTINCT cust_id) AS cust_cnt, "
                "ROUND(SUM(aum_wan), 2) AS total_aum_wan "
                f"FROM ads_cust_hnw_profile{w_clause} "
                "GROUP BY industry_name ORDER BY total_aum_wan DESC"
            )
        else:
            where_parts: List[str] = []
            if grounded.org_ids:
                branch_ids = [o for o in grounded.org_ids if o.endswith("00") and o != "000000"]
                leaf_ids = [o for o in grounded.org_ids if not o.endswith("00")]
                if branch_ids:
                    where_parts.append(f"branch_id IN ({', '.join(repr(o) for o in branch_ids)})")
                if leaf_ids:
                    where_parts.append(f"org_id IN ({', '.join(repr(o) for o in leaf_ids)})")
            if "min_txn_wan" in grounded.extra_filters:
                where_parts.append(f"max_single_txn_90d_wan > {grounded.extra_filters['min_txn_wan']}")
            if grounded.extra_filters.get("hold_private_fund") == 1:
                where_parts.append("hold_private_fund = 1")
            if grounded.extra_filters.get("hold_structured_dep") == 1:
                where_parts.append("hold_structured_dep = 1")
            if "cust_tier" in grounded.extra_filters:
                where_parts.append(f"cust_tier = '{grounded.extra_filters['cust_tier']}'")
            w_sql = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
            out_sql = (
                "SELECT branch_name, COUNT(DISTINCT cust_id) AS hnw_cust_cnt, "
                "ROUND(SUM(aum_wan), 2) AS total_aum_wan "
                f"FROM ads_cust_hnw_profile{w_sql} "
                "GROUP BY branch_name ORDER BY hnw_cust_cnt DESC"
            )

        if token_tracker:
            token_tracker.record_llm_call(
                stage=f"l2_sql_gen_attempt_{attempt + 1}",
                model_tier="large",
                prompt_text=f"{sys_p}\n{usr_p}",
                completion_text=out_sql,
            )
        return out_sql

    # ------------------------------------------------------------------
    # PTC (Programmatic Tool Calling) Dynamic Python Code Generation & Feedback Repair
    # ------------------------------------------------------------------
    def generate_ptc_code(
        self,
        grounded: GroundedQuery,
        previous_feedback: Optional[str] = None,
        attempt: int = 1,
        token_tracker: Optional[RequestTokenTracker] = None,
    ) -> str:
        sys_p = (
            "你是金融量化分析Python编程Agent(Programmatic Tool Calling)。只输出纯Python代码，不要Markdown代码块。\n"
            "环境已注入函数 `call_mcp_tool(tool_name: str, arguments: dict) -> list[dict]`，仅允许 import math, statistics, json, pandas, numpy。\n"
            "严禁 import os/sys/subprocess/socket 或访问任何双下划线属性；最终浓缩结果必须赋值给字典变量 `result = {...}`。"
        )
        usr_p = f"用户分析需求: {grounded.raw_query}\n机构过滤: {grounded.org_ids}\n日期: {grounded.end_date}"
        if previous_feedback:
            usr_p += f"\n\n【上一轮沙箱执行报错反馈，请修正列名或逻辑】: {previous_feedback}"

        if self.is_live_llm:
            raw = self.generate_text(
                sys_p, usr_p, tier="large", stage=f"ptc_code_gen_turn_{attempt}", token_tracker=token_tracker
            ).strip()
            return re.sub(r"^```(?:python)?|```$", "", raw, flags=re.I | re.M).strip()

        q = grounded.raw_query
        org_arg = repr(grounded.org_ids)
        bdate = grounded.end_date or "2026-12-07"

        # Adversarial sandbox escape probe (to verify PythonASTSecurityGuard blocks it!)
        if "import os" in q or "沙箱逃逸" in q:
            code = "import os\nresult = {'env': str(os.environ)}"
        # Corporate vs Retail Deposit Structure Share dynamic calculation
        elif "对公占比" in q or "结构占比" in q:
            code = f"""
import pandas as pd
corp_rows = call_mcp_tool("query_financial_metrics_dsl", {{
    "metrics": ["deposit_bal_eod"], "dimensions": ["branch_name"],
    "org_ids": {org_arg}, "biz_date": "{bdate}", "business_line": "CORP"
}})
ret_rows = call_mcp_tool("query_financial_metrics_dsl", {{
    "metrics": ["deposit_bal_eod"], "dimensions": ["branch_name"],
    "org_ids": {org_arg}, "biz_date": "{bdate}", "business_line": "RETAIL"
}})
df_c = pd.DataFrame(corp_rows).rename(columns={{"deposit_bal_eod": "corp_dep_wan"}})
df_r = pd.DataFrame(ret_rows).rename(columns={{"deposit_bal_eod": "retail_dep_wan"}})
df = pd.merge(df_c, df_r, on="branch_name")
df["total_dep_wan"] = (df["corp_dep_wan"] + df["retail_dep_wan"]).round(2)
df["corp_share_pct"] = (df["corp_dep_wan"] * 100.0 / df["total_dep_wan"]).round(2)
df = df.sort_values("corp_share_pct", ascending=False)
result = {{
    "branch_count": int(len(df)),
    "avg_corp_share_pct": round(float(df["corp_share_pct"].mean()), 2),
    "table_rows": df.to_dict(orient="records"),
}}
""".strip()
        # Loan-to-Deposit Ratio (存贷比) + NPL Ratio Correlation & Median Risk Screening
        # Attempt 1 deliberately uses wrong column `loan_amount` when "相关性" or "相关系数" is asked,
        # triggering real sandbox KeyError + MCP column schema feedback -> Attempt 2 self-repairs!
        elif ("相关系数" in q or "相关性" in q) and attempt == 1 and previous_feedback is None:
            code = f"""
import pandas as pd
bal_rows = call_mcp_tool("query_financial_metrics_dsl", {{
    "metrics": ["deposit_bal_eod", "loan_bal_eod"],
    "dimensions": ["org_name"],
    "org_ids": {org_arg},
    "biz_date": "{bdate}"
}})
df = pd.DataFrame(bal_rows)
# Deliberate column mistake (`loan_amount` instead of `loan_bal_eod`) to test multi-turn feedback!
df["ldr_pct"] = (df["loan_amount"] * 100.0 / df["deposit_bal_eod"]).round(2)
result = {{"table_rows": df.to_dict(orient="records")}}
""".strip()
        else:
            dim = "branch_name" if ("分行" in q and "支行" not in q) else "org_name"
            code = f"""
import pandas as pd
bal_rows = call_mcp_tool("query_financial_metrics_dsl", {{
    "metrics": ["deposit_bal_eod", "loan_bal_eod"],
    "dimensions": ["{dim}"],
    "org_ids": {org_arg},
    "biz_date": "{bdate}"
}})
npl_rows = call_mcp_tool("query_npl_regulatory_metrics", {{
    "metrics": ["npl_ratio"],
    "dimensions": ["{dim}"],
    "org_ids": {org_arg},
    "biz_date": "{bdate}"
}})
df = pd.merge(pd.DataFrame(bal_rows), pd.DataFrame(npl_rows), on="{dim}")
df["ldr_pct"] = (df["loan_bal_eod"] * 100.0 / df["deposit_bal_eod"]).round(2)
median_npl = round(float(df["npl_ratio"].median()), 4)
raw_corr = df["ldr_pct"].corr(df["npl_ratio"]) if len(df) > 1 else 0.0
corr_val = 0.0 if pd.isna(raw_corr) else round(float(raw_corr), 4)
ldr_threshold = 75.0
risk_df = df[(df["ldr_pct"] > ldr_threshold) & (df["npl_ratio"] > median_npl)].sort_values("npl_ratio", ascending=False)
target_df = risk_df if len(risk_df) > 0 else df.sort_values("ldr_pct", ascending=False)
result = {{
    "total_orgs_evaluated": int(len(df)),
    "ldr_threshold_pct": ldr_threshold,
    "avg_ldr_pct": round(float(df["ldr_pct"].mean()), 2),
    "median_npl_pct": median_npl,
    "pearson_corr": corr_val,
    "high_risk_count": int(len(risk_df)),
    "table_rows": target_df[["{dim}", "deposit_bal_eod", "loan_bal_eod", "ldr_pct", "npl_ratio"]].to_dict(orient="records"),
}}
""".strip()

        if token_tracker:
            token_tracker.record_llm_call(
                stage=f"ptc_code_gen_turn_{attempt}",
                model_tier="large",
                prompt_text=f"{sys_p}\n{usr_p}",
                completion_text=code,
            )
        return code

    def summarize_ptc_result(
        self,
        query: str,
        distilled_result: Dict[str, Any],
        self_repaired: bool = False,
        token_tracker: Optional[RequestTokenTracker] = None,
    ) -> str:
        sys_p = "你是银行量化风控与资产负债分析师。仅根据PTC沙箱输出的浓缩JSON撰写精准分析结论，严禁编造任何数字。"
        usr_p = f"问题: {query}\nPTC浓缩计算结果:\n{json.dumps(distilled_result, ensure_ascii=False)}"
        if self.is_live_llm:
            return self.generate_text(
                sys_p, usr_p, tier="large", stage="ptc_summary", token_tracker=token_tracker
            )

        repair_tag = "（已通过多轮代码执行反馈自动修复列名异常）" if self_repaired else ""
        if "avg_corp_share_pct" in distilled_result:
            rows = distilled_result.get("table_rows", [])
            items = "；".join(
                f"{r['branch_name']}（对公占比 {r['corp_share_pct']:.2f}%，总存款 {r['total_dep_wan']:,.2f} 万元）"
                for r in rows
            )
            out = (
                f"【PTC 动态程序化计算报告·存款条线结构分析】{repair_tag}\n"
                f"1. 覆盖机构平均对公存款占比：{distilled_result['avg_corp_share_pct']:.2f}%。\n"
                f"2. 分机构明细：{items}。"
            )
        else:
            rows = distilled_result.get("table_rows", [])
            dim_key = "branch_name" if (rows and "branch_name" in rows[0]) else "org_name"
            top_items = "；".join(
                f"{r[dim_key]}（存贷比 {r['ldr_pct']:.2f}%，不良率 {r['npl_ratio']:.4f}%）"
                for r in rows[:5]
            )
            out = (
                f"【PTC 动态程序化计算报告·存贷比与不良率联合诊断】{repair_tag}\n"
                f"1. 总体统计：沙箱经 MCP Stdio 连续拉取两路指标在内存合并，均值存贷比 {distilled_result['avg_ldr_pct']:.2f}%，"
                f"不良率中位数 {distilled_result['median_npl_pct']:.4f}%，存贷比与不良率皮尔逊相关系数为 {distilled_result['pearson_corr']}。\n"
                f"2. 高风险筛查（存贷比 > 75% 且不良率高于中位数）：共命中 {distilled_result['high_risk_count']} 家机构。\n"
                f"3. 重点机构明细：{top_items}。"
            )

        if token_tracker:
            token_tracker.record_llm_call(
                stage="ptc_summary",
                model_tier="large",
                prompt_text=f"{sys_p}\n{usr_p}",
                completion_text=out,
            )
        return out

    # ------------------------------------------------------------------
    # L3 Fixed Quantitative Sandbox Narrative Summary
    # ------------------------------------------------------------------
    def summarize_attribution(
        self,
        query: str,
        method: str,
        sandbox_result: Dict[str, Any],
        critic_feedback: Optional[str] = None,
        inject_hallucination_once: bool = False,
        token_tracker: Optional[RequestTokenTracker] = None,
    ) -> str:
        sys_p = (
            "你是资深银行资产负债与经营分析专家。严格根据给定的沙箱精确JSON结果撰写归因汇报摘要，"
            "禁止编造或修改任何数字。"
        )
        usr_p = f"问题: {query}\n算法: {method}\n精确结果:\n{json.dumps(sandbox_result, ensure_ascii=False)}"
        if critic_feedback:
            usr_p += f"\n【Fact-Check核验修正要求】: {critic_feedback}"

        if self.is_live_llm:
            return self.generate_text(
                sys_p, usr_p, tier="large", stage="l3_narrative_draft", token_tracker=token_tracker
            )

        if inject_hallucination_once and not critic_feedback:
            out = "【错误草稿】本月零售 AUM 下降了 999,999.00 万元（幅度 -88.88%）。"
        elif method == "LMDI_VOLUME_RATE":
            i0 = sandbox_result["prev_income_wan"]
            i1 = sandbox_result["curr_income_wan"]
            diff = sandbox_result["total_income_diff_wan"]
            pct = sandbox_result["total_pct_change"]
            vol_eff = sandbox_result["volume_effect_wan"]
            rate_eff = sandbox_result["rate_effect_wan"]
            r0 = sandbox_result["prev_avg_rate_pct"]
            r1 = sandbox_result["curr_avg_rate_pct"]
            out = (
                f"【对公贷款利息收入 LMDI 量价零残差归因报告（{sandbox_result['prev_month']} → {sandbox_result['curr_month']}）】\n"
                f"1. 总体变动：月度贷款利息收入由 {i0:,.2f} 万元变动至 {i1:,.2f} 万元，"
                f"净变动 {diff:+,.2f} 万元（环比 {pct:+.2f}%）。\n"
                f"2. 量价效应分解（以量补价评估）：\n"
                f"   - 规模扩张效应（Volume Effect）：贡献 {vol_eff:+,.2f} 万元（信贷投放规模由 "
                f"{sandbox_result['prev_principal_wan']:,.2f} 万元增至 {sandbox_result['curr_principal_wan']:,.2f} 万元）；\n"
                f"   - 利率重定价效应（Rate Effect）：贡献 {rate_eff:+,.2f} 万元（加权执行利率由 {r0:.4f}% 降至 {r1:.4f}%）；\n"
                f"   - 分解残差：0.00 万元（LMDI 对数平均权重严格闭合）。\n"
                f"3. 结论：信贷规模增长有效对冲了 LPR 下调带来的收益率收窄压力，成功实现“以量补价”。"
            )
        elif method == "TIMESERIES_ANOMALY":
            anoms = sandbox_result.get("anomalies", [])
            if not anoms:
                out = f"在 {sandbox_result['start_date']} 至 {sandbox_result['end_date']} 期间未检测到超阈值时序异动。"
            else:
                top = anoms[0]
                out = (
                    f"【时序异动检测报告（Rolling Z-Score + IQR 双重检验）】\n"
                    f"1. 扫描区间：{sandbox_result['start_date']} 至 {sandbox_result['end_date']}（共 {sandbox_result['series_days']} 天）。\n"
                    f"2. 核心异常点：定位到 {top['biz_date']} 发生显著正向尖峰异动，当日数值达 {top['value_wan']:,.2f} 万元，"
                    f"较局部稳健基线 {top['baseline_wan']:,.2f} 万元偏离 {top['deviation_wan']:+,.2f} 万元"
                    f"（偏离幅度 {top['deviation_pct']:+.2f}%，Z-Score 达 {top['z_score']}）。\n"
                    f"3. 建议排查该日对公大额季末/月末集中结算或财政资金集中到账流水。"
                )
        else:
            total_prev = sandbox_result["total_prev_wan"]
            total_curr = sandbox_result["total_curr_wan"]
            total_diff = sandbox_result["total_diff_wan"]
            pct_change = sandbox_result["total_pct_change"]
            direction = "下降" if total_diff < 0 else "增长"
            lines = [
                f"【零售 AUM Adtributor 多维根因归因摘要（{sandbox_result['prev_month']} → {sandbox_result['curr_month']}）】",
                f"1. 总体表现：零售 AUM 由 {total_prev:,.2f} 万元变动至 {total_curr:,.2f} 万元，"
                f"环比{direction} {abs(total_diff):,.2f} 万元（变动幅度 {pct_change:+.2f}%）。",
            ]
            roots = sandbox_result.get("top_root_causes", [])
            if roots:
                rc_text = "；".join(
                    f"{r['dimension']}={r['element']}（变动 {r['diff_wan']:+,.2f} 万元，解释力 {r['contribution_pct']:.2f}%）"
                    for r in roots[:3]
                )
                lines.append(f"2. Adtributor 核心根因定位（EP + JS散度排序）：{rc_text}。")
            if sandbox_result.get("by_branch"):
                b0 = sandbox_result["by_branch"][0]
                lines.append(
                    f"3. 重点机构聚焦：【{b0['branch_name']}】变动 {b0['diff_wan']:+,.2f} 万元（贡献率 {b0['contribution_pct']:.2f}%）。"
                )
            if sandbox_result.get("by_product"):
                p0 = sandbox_result["by_product"][0]
                lines.append(
                    f"4. 重点产品聚焦：【{p0['product_category']}】变动 {p0['diff_wan']:+,.2f} 万元（贡献率 {p0['contribution_pct']:.2f}%）。"
                )
            out = "\n".join(lines)

        if token_tracker:
            token_tracker.record_llm_call(
                stage="l3_narrative_draft",
                model_tier="large",
                prompt_text=f"{sys_p}\n{usr_p}",
                completion_text=out,
            )
        return out
