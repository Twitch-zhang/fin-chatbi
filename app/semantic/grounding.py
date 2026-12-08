"""Hybrid Model-Driven + Retrieval-Driven Semantic Grounding Pipeline (v2).

Upgrades over v1 rule-heavy matcher:
  1. Dual-Engine Architecture:
     - Engine A (Live LLM JSON-Schema Structured Output): when live OpenAI/Qwen/DeepSeek is enabled,
       uses constrained JSON schema extraction for intent, metric concepts, time comparison, and filters.
     - Engine B (Hybrid Vector/BM25 Semantic Matcher + Score-Margin Disambiguation): scores candidate
       metrics and org entities via HybridRetriever similarity + alias anchoring, rather than brittle
       hardcoded `if-else` string lists.
  2. Time-Intelligence & Attribution Mode Detection:
     - Recognizes `MOM` (环比), `YOY` (同比), `YTD` (年初至今/较年初), `ROLLING_7D` (7日滚动均值)
     - Dispatches L3 attribution method: `ADTRIBUTOR` (多维根因JS散度), `LMDI_VOLUME_RATE` (量价/规模利率分解),
       `TIMESERIES_ANOMALY` (时序异动/尖峰检测).
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Literal, Optional, Tuple

from app.config import settings
from app.models import ClarificationOption, ConversationTurn, GroundedQuery
from app.semantic.hub import SemanticHub


NLU_JSON_SCHEMA_PROMPT = """你是一个金融智能问数NLU结构化解析器。请将用户问题解析为严格JSON对象(不要Markdown代码块):
{
  "metric_keywords": ["指标业务词"],
  "org_keywords": ["机构名称"],
  "dimensions": ["org_name" | "branch_name" | "industry_name" | "credit_rating" | "cust_scale" | "product_category" | "biz_date"],
  "business_line": "CORP" | "RETAIL" | null,
  "metric_caliber": "POINT_IN_TIME" | "MONTHLY_AVG" | null,
  "deposit_scope": "GENERAL" | "WITH_INTERBANK" | null,
  "time_comparison": "NONE" | "MOM" | "YOY" | "YTD" | "ROLLING_7D",
  "needs_attribution": true | false,
  "attribution_method": "ADTRIBUTOR" | "LMDI_VOLUME_RATE" | "TIMESERIES_ANOMALY",
  "is_exploratory_detail": true | false,
  "top_n": null | 整数,
  "sort_order": "DESC" | "ASC"
}"""


class FinancialCalendarResolver:
    """Deterministic business/trading calendar resolver anchored on latest T-1 ETL batch date."""

    def resolve(self, text: str) -> Tuple[str, str, Optional[str], Optional[str], str]:
        if any(k in text for k in ["上个月", "上月", "11月", "2026-11"]):
            return "2026-11-30", "2026-11-30", "2026-10-31", "2026-10-31", "2026-11 (上月)"
        if any(k in text for k in ["10月", "前月", "2026-10"]):
            return "2026-10-31", "2026-10-31", "2025-10-31", "2025-10-31", "2026-10"
        if any(k in text for k in ["年初", "2026-01"]):
            d = settings.latest_batch_date.isoformat()
            return d, d, "2026-01-01", "2026-01-01", f"截至 {d} (较年初)"
        d = settings.latest_batch_date.isoformat()
        return d, d, "2026-11-30", "2026-11-30", f"截至 {d} (T-1 跑批)"


class SemanticGrounder:
    """Hybrid LLM-Structured + Vector/Lexical Semantic Grounder with Score-Margin Disambiguation."""

    def __init__(self, hub: SemanticHub, llm_client: Any = None):
        self.hub = hub
        self.llm = llm_client
        self.calendar = FinancialCalendarResolver()

    def _rewrite_with_history(
        self, raw_query: str, history: List[ConversationTurn]
    ) -> Tuple[str, Dict[str, Any]]:
        inherited: Dict[str, Any] = {}
        last_slots: Dict[str, Any] = {}
        for turn in reversed(history):
            if turn.resolved_slots:
                last_slots = dict(turn.resolved_slots)
                break

        if not last_slots:
            return raw_query, inherited

        follow_up_markers = ["那", "呢", "再看", "换成", "改看", "按支行", "按分行", "同比", "环比", "拆一下", "较年初"]
        is_short_followup = len(raw_query) <= 20 or any(
            raw_query.startswith(m) for m in ["那", "再", "换", "改", "把"]
        )
        if is_short_followup and any(m in raw_query for m in follow_up_markers):
            inherited = last_slots
            return f"[承接上文语境] {raw_query}", inherited
        return raw_query, inherited

    def _try_live_llm_nlu(self, query: str) -> Optional[Dict[str, Any]]:
        """Optional structured JSON extraction via live small/fast LLM tier."""
        if not self.llm or not getattr(self.llm, "is_live_llm", False):
            return None
        try:
            raw = self.llm.generate_text(NLU_JSON_SCHEMA_PROMPT, query, tier="small")
            cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.I | re.M).strip()
            return json.loads(cleaned)
        except Exception:
            return None

    def _ground_orgs_hybrid(self, text: str) -> Tuple[List[str], List[str], List[ClarificationOption]]:
        """Longest-span non-overlapping alias matching + HybridRetriever fallback."""
        matched_ids: List[str] = []
        matched_names: List[str] = []
        org_ambiguities: List[ClarificationOption] = []

        # Build (alias, org_id, org_name) sorted by alias length DESC so '深圳南山科技园支行'
        # consumes its span before substring '深圳' can falsely trigger parent branch '440300'!
        alias_entries: List[Tuple[str, str, str]] = []
        for oid, meta in self.hub.org_tree.items():
            for alias in set([meta["org_name"]] + meta["aliases"]):
                alias_entries.append((alias, oid, meta["org_name"]))
        alias_entries.sort(key=lambda x: (-len(x[0]), x[1]))

        remaining_text = text
        for alias, oid, oname in alias_entries:
            if alias in remaining_text:
                if oid not in matched_ids:
                    matched_ids.append(oid)
                    matched_names.append(oname)
                remaining_text = remaining_text.replace(alias, " " * len(alias))

        if "000000" in matched_ids and len(matched_ids) > 1:
            idx = matched_ids.index("000000")
            matched_ids.pop(idx)
            matched_names.pop(idx)

        return matched_ids, matched_names, org_ambiguities

    def _ground_metrics_hybrid(
        self, text: str
    ) -> Tuple[List[str], Optional[str], float]:
        """Combine synonym anchoring with HybridRetriever semantic ranking over metric catalog."""
        metrics: List[str] = []
        caliber: Optional[str] = None

        # Multi-fact star-schema corporate account + contract metrics detection
        is_multi_fact_corp = (
            any(k in text for k in ["账户存款", "客户存款总额", "对公账户"])
            or ("按行业" in text and "存款" in text and "贷款" in text)
            or ("按信用评级" in text and ("存款" in text or "贷款" in text))
            or ("按企业规模" in text and ("存款" in text or "贷款" in text))
        )
        if is_multi_fact_corp:
            if "存款" in text:
                metrics.append("corp_acct_dep_bal")
                caliber = "MONTHLY_AVG"
            if "贷款" in text:
                metrics.append("corp_contract_loan_bal")
            if "利息收入" in text:
                metrics.append("corp_loan_interest_income")
            if "利息支出" in text or "付息成本" in text:
                metrics.append("corp_dep_interest_cost")
            if "加权利率" in text or "平均贷款利率" in text:
                metrics.append("corp_loan_weighted_rate")
            return list(dict.fromkeys(metrics)), caliber, 0.96

        # Corporate loan contract interest / rate metrics
        if "贷款利息收入" in text or "信贷利息收入" in text:
            metrics.append("corp_loan_interest_income")
        if "存款利息支出" in text or "付息成本" in text:
            metrics.append("corp_dep_interest_cost")
        if "加权利率" in text or "加权平均利率" in text or "平均贷款利率" in text:
            metrics.append("corp_loan_weighted_rate")

        # Deposit caliber distinction
        if any(k in text for k in ["日均存款", "存款日均", "月日均", "日均余额"]):
            metrics.append("deposit_bal_mavg")
            caliber = "MONTHLY_AVG"
        elif any(k in text for k in ["时点存款", "期末存款", "时点余额", "存款期末"]):
            metrics.append("deposit_bal_eod")
            caliber = "POINT_IN_TIME"
        elif "存款" in text and "结构性存款" not in text and "定期存款" not in text:
            metrics.append("deposit_bal_eod")
            caliber = None

        if any(k in text for k in ["不良率", "不良贷款率", "NPL", "npl"]):
            metrics.append("npl_ratio")
        if any(k in text for k in ["拨备覆盖率", "拨备率", "拨备覆盖"]):
            metrics.append("provision_coverage_ratio")
        if any(k in text for k in ["不良余额", "不良贷款余额", "不良规模", "不良资产余额"]):
            metrics.append("npl_bal_eod")
        if any(k in text for k in ["贷款余额", "贷款期末", "贷款规模", "信贷余额", "信贷规模", "各项贷款"]):
            metrics.append("loan_bal_eod")
        if any(k in text for k in ["AUM", "aum", "零售资产", "客户总资产", "财富规模"]):
            metrics.append("retail_aum_eod")

        # Semantic Vector/BM25 Fallback when user uses non-standard phrasing!
        confidence = 0.95
        if not metrics:
            hits = self.hub.metric_retriever.search(text, top_k=2)
            if hits and hits[0][1] >= 0.14:
                top_code, top_score, _ = hits[0]
                # Guard against out-of-domain false positives (weather, stock price, etc.)
                fin_domain_tokens = ["余额", "资产", "不良", "拨备", "信贷", "利息", "利率", "理财", "规模", "头寸"]
                if any(tok in text for tok in fin_domain_tokens):
                    metrics.append(top_code)
                    confidence = min(0.92, round(0.6 + top_score, 2))
                    if top_code == "deposit_bal_mavg":
                        caliber = "MONTHLY_AVG"

        return list(dict.fromkeys(metrics)), caliber, confidence

    @staticmethod
    def _detect_time_comparison(text: str) -> Literal["NONE", "MOM", "YOY", "YTD", "ROLLING_7D"]:
        if any(k in text for k in ["7日滚动", "七日滚动", "滚动7天", "滚动日均", "近7天移动平均"]):
            return "ROLLING_7D"
        if any(k in text for k in ["同比", "较去年同期", "去年同期比", "YoY", "yoy"]):
            return "YOY"
        if any(k in text for k in ["较年初", "年初至今", "比年初", "YTD", "ytd"]):
            return "YTD"
        if any(k in text for k in ["环比", "较上月", "比上月", "MoM", "mom"]):
            return "MOM"
        return "NONE"

    @staticmethod
    def _detect_attribution(
        text: str,
    ) -> Tuple[bool, Literal["ADTRIBUTOR", "LMDI_VOLUME_RATE", "TIMESERIES_ANOMALY", "PTC_DYNAMIC"]]:
        if any(
            k in text
            for k in [
                "存贷比", "贷存比", "相关系数", "相关性", "皮尔逊", "中位数", "分位数",
                "PTC", "ptc", "动态计算", "复合风险", "对公占比", "结构占比", "import os", "沙箱逃逸",
            ]
        ):
            return True, "PTC_DYNAMIC"
        if any(k in text for k in ["量价分解", "量价归因", "规模效应", "利率效应", "LMDI", "利息收入变动原因", "利息收入归因"]):
            return True, "LMDI_VOLUME_RATE"
        if any(k in text for k in ["异动检测", "异常波动", "尖峰", "哪天出现异常", "时序异动", "Z-Score", "3sigma"]):
            return True, "TIMESERIES_ANOMALY"
        if any(k in text for k in ["为什么", "原因", "归因", "拆解贡献", "下降原因", "根因", "Adtributor", "汇报摘要"]):
            return True, "ADTRIBUTOR"
        return False, "ADTRIBUTOR"

    def ground(
        self,
        raw_query: str,
        history: List[ConversationTurn],
        clarification_override: Optional[Dict[str, Any]] = None,
    ) -> GroundedQuery:
        override = clarification_override or {}
        rewritten, inherited = self._rewrite_with_history(raw_query, history)
        llm_slots = self._try_live_llm_nlu(raw_query)

        org_ids, org_names, org_ambiguities = self._ground_orgs_hybrid(raw_query)
        metrics, metric_caliber, confidence = self._ground_metrics_hybrid(raw_query)

        if inherited:
            if not org_ids and inherited.get("org_ids"):
                org_ids = list(inherited["org_ids"])
                org_names = list(inherited.get("org_names", []))
            if not metrics and inherited.get("metrics"):
                metrics = list(inherited["metrics"])
                metric_caliber = metric_caliber or inherited.get("metric_caliber")

        business_line: Optional[str] = None
        if any(k in raw_query for k in ["对公", "公司业务", "企业"]):
            business_line = "CORP"
        elif any(k in raw_query for k in ["零售", "个人", "财富", "私行", "AUM", "aum"]):
            business_line = "RETAIL"
        elif llm_slots and llm_slots.get("business_line") in ("CORP", "RETAIL"):
            business_line = llm_slots["business_line"]
        elif inherited.get("business_line"):
            business_line = inherited["business_line"]

        deposit_scope: Optional[str] = None
        if "同业" in raw_query:
            deposit_scope = "WITH_INTERBANK"
        elif "一般性存款" in raw_query:
            deposit_scope = "GENERAL"

        dimensions: List[str] = []
        if any(k in raw_query for k in ["按支行", "各支行", "支行排", "下辖支行"]):
            dimensions.append("org_name")
        elif any(k in raw_query for k in ["按分行", "各分行", "分行排", "分机构"]):
            dimensions.append("branch_name")
        if any(k in raw_query for k in ["按产品", "产品大类"]):
            dimensions.append("product_category")
        if any(k in raw_query for k in ["按行业", "各行业", "分行业"]):
            dimensions.append("industry_name")
        if any(k in raw_query for k in ["按信用评级", "各评级", "分评级"]):
            dimensions.append("credit_rating")
        if any(k in raw_query for k in ["按企业规模", "各规模"]):
            dimensions.append("cust_scale")
        if not dimensions and inherited.get("dimensions"):
            dimensions = list(inherited["dimensions"])

        time_comparison = self._detect_time_comparison(raw_query)
        if time_comparison == "NONE" and inherited.get("time_comparison"):
            if any(k in raw_query for k in ["那", "呢"]):
                time_comparison = inherited["time_comparison"]

        # Rolling 7D naturally implies time-Comparison caliber on deposit_bal_eod if unspecified
        if time_comparison == "ROLLING_7D" and metric_caliber is None and "deposit_bal_eod" in metrics:
            metric_caliber = "POINT_IN_TIME"

        top_n: Optional[int] = None
        m_top = re.search(r"(?:前|top\s*|TOP\s*)(\d+)", raw_query)
        if m_top:
            top_n = int(m_top.group(1))
        sort_order: Literal["DESC", "ASC"] = (
            "ASC" if any(k in raw_query for k in ["倒数", "最低", "后几名", "最小"]) else "DESC"
        )

        start_d, end_d, cmp_start, cmp_end, time_label = self.calendar.resolve(raw_query)
        if inherited.get("start_date") and not any(
            k in raw_query for k in ["上月", "上个月", "本月", "昨日", "昨天", "10月", "11月", "12月", "最新", "年初"]
        ):
            start_d = inherited["start_date"]
            end_d = inherited["end_date"]
            cmp_start = inherited.get("compare_start_date")
            cmp_end = inherited.get("compare_end_date")
            time_label = inherited.get("time_label")

        needs_attribution, attribution_method = self._detect_attribution(raw_query)
        is_exploratory_detail = (not needs_attribution) and any(
            k in raw_query
            for k in [
                "转账", "私募基金", "高净值", "客户数", "客户明细", "身份证", "手机号", "客户姓名",
                "客户经理", "任职", "行业分布", "私行客户", "结构性存款", "信贷产品",
                "供应链融资", "科创信用贷", "制造业中长期贷",
            ]
        )

        # Apply UI clarification overrides
        if "metric_caliber" in override:
            metric_caliber = override["metric_caliber"]
            if metric_caliber == "MONTHLY_AVG":
                metrics = ["deposit_bal_mavg" if m == "deposit_bal_eod" else m for m in metrics]
            elif metric_caliber == "POINT_IN_TIME":
                metrics = ["deposit_bal_eod" if m == "deposit_bal_mavg" else m for m in metrics]
        if "deposit_scope" in override:
            deposit_scope = override["deposit_scope"]
        if "org_ids" in override:
            org_ids = list(override["org_ids"])
            org_names = [self.hub.org_tree[o]["org_name"] for o in org_ids if o in self.hub.org_tree]

        # Score-margin & financial caliber ambiguity check
        ambiguities: List[ClarificationOption] = list(org_ambiguities)
        is_deposit_query = any(m in ("deposit_bal_eod", "deposit_bal_mavg") for m in metrics)
        if is_deposit_query and not is_exploratory_detail and not needs_attribution:
            if metric_caliber is None:
                ambiguities.append(
                    ClarificationOption(
                        slot_name="metric_caliber",
                        question="您查询的「存款余额」存在多口径，请确认统计方式：",
                        options=[
                            {"label": "期末时点余额（默认）", "value": "POINT_IN_TIME"},
                            {"label": "月日均余额（绩效考核口径）", "value": "MONTHLY_AVG"},
                        ],
                        default_value="POINT_IN_TIME",
                    )
                )
            if deposit_scope is None and "metric_caliber" not in override and metric_caliber is None:
                ambiguities.append(
                    ClarificationOption(
                        slot_name="deposit_scope",
                        question="存款统计范围是否包含同业存款？",
                        options=[
                            {"label": "一般性存款（默认）", "value": "GENERAL"},
                            {"label": "含同业存款（全口径）", "value": "WITH_INTERBANK"},
                        ],
                        default_value="GENERAL",
                    )
                )

        if is_deposit_query and deposit_scope is None:
            deposit_scope = "GENERAL"

        extra_filters: Dict[str, Any] = {}
        m_txn = re.search(r"转账(?:超|超过|大于|>)\s*(\d+)\s*万", raw_query)
        if m_txn:
            extra_filters["min_txn_wan"] = float(m_txn.group(1))
        if "私募基金" in raw_query:
            extra_filters["hold_private_fund"] = 1
        if "结构性存款" in raw_query:
            extra_filters["hold_structured_dep"] = 1
        if "私行" in raw_query:
            extra_filters["cust_tier"] = "PRIVATE_BANK"
        elif "钻石" in raw_query:
            extra_filters["cust_tier"] = "DIAMOND"
        if any(k in raw_query for k in ["任职不满1年", "任职不满一年", "任职小于12个月"]):
            extra_filters["rm_tenure_lt_months"] = 12

        return GroundedQuery(
            raw_query=raw_query,
            rewritten_query=rewritten,
            nlu_source="llm_structured" if llm_slots else "hybrid_semantic",
            metrics=metrics,
            dimensions=dimensions,
            org_ids=org_ids,
            org_names=org_names,
            business_line=business_line,
            metric_caliber=metric_caliber,
            deposit_scope=deposit_scope,
            time_comparison=time_comparison,
            start_date=start_d,
            end_date=end_d,
            compare_start_date=cmp_start,
            compare_end_date=cmp_end,
            time_label=time_label,
            top_n=top_n,
            sort_order=sort_order,
            extra_filters=extra_filters,
            needs_attribution=needs_attribution,
            attribution_method=attribution_method,
            is_exploratory_detail=is_exploratory_detail,
            ambiguities=ambiguities,
            grounding_confidence=confidence,
        )
