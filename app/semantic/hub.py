"""Unified Semantic & Knowledge Hub shared by L1, L2, and L3 engines (v2).

Provides:
  - Governed financial metric definitions across single-fact & multi-fact star schemas
  - Hierarchical organization dictionary (HQ -> Branch -> Sub-branch expansion)
  - Controlled ADS/Fact/Dim table metadata, partition-key policies & PII column registry
  - Golden SQL few-shot library (supports dynamic flywheel ingestion)
  - Hybrid Retriever (BM25-style keyword + char-ngram TF-IDF cosine + RRF fusion)
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class MetricDefinition:
    code: str
    display_name: str
    synonyms: List[str]
    table: str
    metric_type: str  # POINT_IN_TIME | MONTHLY_AVG | RATIO | PERIOD_SUM
    sql_expr: str
    unit: str
    default_scope: Optional[str] = None
    description: str = ""


@dataclass
class TableMetadata:
    table_name: str
    business_name: str
    description: str
    columns: Dict[str, str]
    sample_values: Dict[str, List[str]]
    pii_columns: List[str] = field(default_factory=list)
    partition_columns: List[str] = field(default_factory=list)
    has_org_rls: bool = True
    allowed_for_l2: bool = True


@dataclass
class GoldenSQLCase:
    question: str
    sql: str
    tags: List[str] = field(default_factory=list)


def _tokenize_zh_en(text: str) -> List[str]:
    """Mixed Chinese character n-gram (1 & 2-gram) + English word tokenizer."""
    text = text.lower()
    en_tokens = re.findall(r"[a-z0-9_]+", text)
    zh_chars = re.findall(r"[\u4e00-\u9fff]", text)
    zh_bigrams = [zh_chars[i] + zh_chars[i + 1] for i in range(len(zh_chars) - 1)]
    return en_tokens + zh_chars + zh_bigrams


class HybridRetriever:
    """RRF-fused Hybrid Retriever combining lexical BM25-like scoring and TF-IDF cosine."""

    def __init__(self, documents: List[Tuple[str, str, Any]]):
        self.documents = documents
        self._doc_tokens: List[List[str]] = [_tokenize_zh_en(text) for _, text, _ in documents]
        self._doc_counters: List[Counter] = [Counter(toks) for toks in self._doc_tokens]
        self._df: Counter = Counter()
        for c in self._doc_counters:
            for tok in c:
                self._df[tok] += 1
        self._n_docs = max(len(documents), 1)
        self._avg_len = sum(len(t) for t in self._doc_tokens) / self._n_docs

    def _idf(self, tok: str) -> float:
        return math.log((self._n_docs + 1.0) / (self._df.get(tok, 0) + 1.0)) + 1.0

    def _bm25_score(self, query_tokens: List[str], doc_idx: int, k1: float = 1.5, b: float = 0.75) -> float:
        counter = self._doc_counters[doc_idx]
        doc_len = len(self._doc_tokens[doc_idx]) or 1
        score = 0.0
        for tok in query_tokens:
            tf = counter.get(tok, 0)
            if tf == 0:
                continue
            idf = self._idf(tok)
            denom = tf + k1 * (1.0 - b + b * (doc_len / max(self._avg_len, 1.0)))
            score += idf * (tf * (k1 + 1.0)) / denom
        return score

    def _tfidf_cosine(self, query_tokens: List[str], doc_idx: int) -> float:
        q_counter = Counter(query_tokens)
        d_counter = self._doc_counters[doc_idx]
        shared = set(q_counter) & set(d_counter)
        if not shared:
            return 0.0
        dot = sum((q_counter[t] * self._idf(t)) * (d_counter[t] * self._idf(t)) for t in shared)
        q_norm = math.sqrt(sum((v * self._idf(t)) ** 2 for t, v in q_counter.items()))
        d_norm = math.sqrt(sum((v * self._idf(t)) ** 2 for t, v in d_counter.items()))
        if q_norm == 0 or d_norm == 0:
            return 0.0
        return dot / (q_norm * d_norm)

    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, float, Any]]:
        if not self.documents:
            return []
        q_tokens = _tokenize_zh_en(query)
        if not q_tokens:
            return []

        bm25_scores = [(i, self._bm25_score(q_tokens, i)) for i in range(len(self.documents))]
        vec_scores = [(i, self._tfidf_cosine(q_tokens, i)) for i in range(len(self.documents))]

        bm25_rank = {idx: rank for rank, (idx, _) in enumerate(sorted(bm25_scores, key=lambda x: -x[1]), 1)}
        vec_rank = {idx: rank for rank, (idx, _) in enumerate(sorted(vec_scores, key=lambda x: -x[1]), 1)}

        fused: List[Tuple[int, float]] = []
        for idx in range(len(self.documents)):
            if bm25_scores[idx][1] <= 0 and vec_scores[idx][1] <= 0:
                continue
            rrf = 1.0 / (60.0 + bm25_rank[idx]) + 1.0 / (60.0 + vec_rank[idx])
            combined = rrf + 0.35 * vec_scores[idx][1]
            fused.append((idx, combined))

        fused.sort(key=lambda x: -x[1])
        return [(self.documents[i][0], round(score, 4), self.documents[i][2]) for i, score in fused[:top_k]]


class SemanticHub:
    """Single source of truth for metrics, star-schema tables, org tree, and Golden SQL."""

    def __init__(self) -> None:
        self.metrics: Dict[str, MetricDefinition] = self._init_metrics()
        self.org_tree: Dict[str, Dict[str, Any]] = self._init_org_tree()
        self.tables: Dict[str, TableMetadata] = self._init_tables()
        self.golden_sqls: List[GoldenSQLCase] = self._init_golden_sqls()
        self.pii_columns: set[str] = {"id_card", "phone", "cust_name", "card_no", "bank_account"}
        self._rebuild_retrievers()

    def _init_metrics(self) -> Dict[str, MetricDefinition]:
        defs = [
            MetricDefinition(
                code="deposit_bal_eod",
                display_name="存款期末时点余额",
                synonyms=["存款时点余额", "期末存款", "时点存款", "存款期末规模"],
                table="ads_fin_core_daily",
                metric_type="POINT_IN_TIME",
                sql_expr="ROUND(SUM(deposit_bal_eod), 2)",
                unit="万元",
                default_scope="GENERAL",
                description="截至统计时点日终的存款余额，严禁跨日期累加。",
            ),
            MetricDefinition(
                code="deposit_bal_mavg",
                display_name="存款月日均余额",
                synonyms=["存款日均", "存款日均余额", "月日均存款", "日均存款余额", "日均存款"],
                table="ads_fin_core_daily",
                metric_type="MONTHLY_AVG",
                sql_expr="ROUND(SUM(deposit_bal_mavg), 2)",
                unit="万元",
                default_scope="GENERAL",
                description="统计月内的日均存款余额，用于分支行绩效考核。",
            ),
            MetricDefinition(
                code="loan_bal_eod",
                display_name="贷款期末余额",
                synonyms=["贷款余额", "各项贷款余额", "贷款规模", "信贷余额", "信贷规模"],
                table="ads_fin_core_daily",
                metric_type="POINT_IN_TIME",
                sql_expr="ROUND(SUM(loan_bal_eod), 2)",
                unit="万元",
                description="截至统计时点的各项贷款本金余额。",
            ),
            MetricDefinition(
                code="npl_bal_eod",
                display_name="不良贷款余额",
                synonyms=["不良余额", "不良贷款规模", "不良资产余额"],
                table="ads_fin_core_daily",
                metric_type="POINT_IN_TIME",
                sql_expr="ROUND(SUM(npl_bal_eod), 2)",
                unit="万元",
                description="五级分类中次级、可疑、损失类贷款余额合计。",
            ),
            MetricDefinition(
                code="npl_ratio",
                display_name="不良贷款率",
                synonyms=["不良率", "NPL", "贷款不良率"],
                table="ads_fin_core_daily",
                metric_type="RATIO",
                sql_expr="ROUND(SUM(npl_bal_eod) * 100.0 / NULLIF(SUM(loan_bal_eod), 0), 4)",
                unit="%",
                description="监管标准公式：SUM(不良贷款余额) / SUM(各项贷款余额) * 100%。",
            ),
            MetricDefinition(
                code="provision_coverage_ratio",
                display_name="拨备覆盖率",
                synonyms=["拨备率", "拨备覆盖"],
                table="ads_fin_core_daily",
                metric_type="RATIO",
                sql_expr="ROUND(SUM(provision_bal_eod) * 100.0 / NULLIF(SUM(npl_bal_eod), 0), 2)",
                unit="%",
                description="监管标准公式：SUM(贷款损失准备) / SUM(不良贷款余额) * 100%。",
            ),
            MetricDefinition(
                code="retail_aum_eod",
                display_name="零售AUM期末余额",
                synonyms=["零售AUM", "AUM", "零售资产管理规模", "客户总资产", "财富AUM"],
                table="ads_fin_core_daily",
                metric_type="POINT_IN_TIME",
                sql_expr="ROUND(SUM(retail_aum_eod), 2)",
                unit="万元",
                description="零售客户金融资产总额（含储蓄、理财、基金、私募等）。",
            ),
            # --- Star-schema Multi-Fact Corporate Account & Contract Metrics (for Anti-Fanout CTE!) ---
            MetricDefinition(
                code="corp_acct_dep_bal",
                display_name="对公账户存款余额",
                synonyms=["对公账户存款", "企业账户存款总额", "对公客户存款总额"],
                table="fact_corp_deposit_acct",
                metric_type="MONTHLY_AVG",
                sql_expr="ROUND(SUM(bal_wan), 2)",
                unit="万元",
                description="对公存款账户明细表汇总余额（1客户对N账户）。",
            ),
            MetricDefinition(
                code="corp_dep_interest_cost",
                display_name="对公存款利息支出",
                synonyms=["存款付息成本", "对公利息支出"],
                table="fact_corp_deposit_acct",
                metric_type="PERIOD_SUM",
                sql_expr="ROUND(SUM(interest_cost_wan), 2)",
                unit="万元",
                description="对公存款月度利息支出合计。",
            ),
            MetricDefinition(
                code="corp_contract_loan_bal",
                display_name="对公合同贷款本金",
                synonyms=["对公合同贷款", "企业合同贷款总额", "对公客户贷款总额"],
                table="fact_corp_loan_contract",
                metric_type="POINT_IN_TIME",
                sql_expr="ROUND(SUM(principal_wan), 2)",
                unit="万元",
                description="对公贷款合同明细表本金汇总（1客户对M笔合同）。",
            ),
            MetricDefinition(
                code="corp_loan_interest_income",
                display_name="对公贷款利息收入",
                synonyms=["贷款利息收入", "对公信贷利息收入"],
                table="fact_corp_loan_contract",
                metric_type="PERIOD_SUM",
                sql_expr="ROUND(SUM(interest_income_wan), 2)",
                unit="万元",
                description="对公贷款合同月度利息收入合计。",
            ),
            MetricDefinition(
                code="corp_loan_weighted_rate",
                display_name="对公贷款加权平均利率",
                synonyms=["贷款加权利率", "对公平均贷款利率"],
                table="fact_corp_loan_contract",
                metric_type="RATIO",
                sql_expr="ROUND(SUM(interest_income_wan) * 12.0 * 100.0 / NULLIF(SUM(principal_wan), 0), 4)",
                unit="%",
                description="年化加权平均贷款执行利率 = SUM(月利息*12)/SUM(本金)。",
            ),
        ]
        return {m.code: m for m in defs}

    def _init_org_tree(self) -> Dict[str, Dict[str, Any]]:
        orgs = [
            ("000000", "总行", 1, None, ["全行", "总行", "全国", "集团"]),
            ("310000", "华东分行", 2, "000000", ["华东", "华东区", "华东分行", "沪杭宁"]),
            ("310101", "上海陆家嘴支行", 3, "310000", ["陆家嘴支行", "上海陆家嘴", "陆家嘴"]),
            ("310102", "杭州西湖支行", 3, "310000", ["西湖支行", "杭州西湖"]),
            ("310103", "南京新街口支行", 3, "310000", ["新街口支行", "南京新街口"]),
            ("440300", "深圳分行", 2, "000000", ["深圳", "深分", "深圳分行", "深圳地区"]),
            ("440301", "深圳福田支行", 3, "440300", ["福田支行", "深圳福田"]),
            ("440302", "深圳南山科技园支行", 3, "440300", ["南山支行", "南山科技园支行", "科技园支行"]),
            ("440303", "深圳罗湖支行", 3, "440300", ["罗湖支行", "深圳罗湖"]),
            ("440304", "深圳前海支行", 3, "440300", ["前海支行", "深圳前海"]),
            ("440305", "深圳宝安支行", 3, "440300", ["宝安支行", "深圳宝安"]),
            ("440306", "深圳龙岗支行", 3, "440300", ["龙岗支行", "深圳龙岗"]),
            ("110000", "北京分行", 2, "000000", ["北京", "北分", "北京分行", "北京地区"]),
            ("110101", "北京金融街支行", 3, "110000", ["金融街支行", "北京金融街"]),
            ("110102", "北京中关村支行", 3, "110000", ["中关村支行", "北京中关村"]),
        ]
        return {
            oid: {"org_id": oid, "org_name": name, "level": lvl, "parent": parent, "aliases": aliases}
            for oid, name, lvl, parent, aliases in orgs
        }

    def expand_org_ids(self, org_ids: List[str]) -> List[str]:
        """Expand HQ/Branch IDs down to leaf sub-branch org_ids for Row-Level Security."""
        result = set(org_ids)
        changed = True
        while changed:
            changed = False
            for oid, meta in self.org_tree.items():
                if meta["parent"] in result and oid not in result:
                    result.add(oid)
                    changed = True
        return sorted(result)

    def _init_tables(self) -> Dict[str, TableMetadata]:
        return {
            "ads_fin_core_daily": TableMetadata(
                table_name="ads_fin_core_daily",
                business_name="金融核心经营指标日快照表",
                description="涵盖各分支行每日对公/零售存款时点与月日均余额、贷款、不良贷款、拨备及零售AUM。",
                columns={
                    "biz_date": "统计日期分区键 (YYYY-MM-DD)",
                    "month_id": "统计月份分区键 (YYYY-MM)",
                    "org_id": "支行机构编码",
                    "branch_id": "一级分行编码",
                    "org_name": "支行名称",
                    "branch_name": "一级分行名称",
                    "business_line": "业务条线 (CORP=对公, RETAIL=零售)",
                    "currency": "币种 (CNY=人民币)",
                    "deposit_scope": "存款范围 (GENERAL=一般性存款, INTERBANK=同业存款)",
                    "deposit_bal_eod": "期末时点存款余额(万元)",
                    "deposit_bal_mavg": "月日均存款余额(万元)",
                    "loan_bal_eod": "期末贷款余额(万元)",
                    "npl_bal_eod": "不良贷款余额(万元)",
                    "provision_bal_eod": "贷款损失准备余额(万元)",
                    "retail_aum_eod": "零售AUM期末余额(万元)",
                },
                sample_values={
                    "branch_name": ["华东分行", "深圳分行", "北京分行"],
                    "business_line": ["CORP", "RETAIL"],
                    "deposit_scope": ["GENERAL", "INTERBANK"],
                },
                partition_columns=["biz_date", "month_id"],
                has_org_rls=True,
            ),
            "dim_corp_customer": TableMetadata(
                table_name="dim_corp_customer",
                business_name="对公核心客户维表",
                description="对公客户所属机构、分行、国标行业、信用评级与企业规模维表。",
                columns={
                    "cust_id": "对公客户唯一ID",
                    "cust_code": "企业客户代号",
                    "org_id": "管户支行编码",
                    "branch_id": "一级分行编码",
                    "branch_name": "一级分行名称",
                    "industry_name": "所属行业 (互联网科技/新能源/高端制造/跨境贸易)",
                    "credit_rating": "内部信用评级 (AAA/AA+/AA/A)",
                    "cust_scale": "企业规模 (大型企业/中型企业/专精特新)",
                },
                sample_values={
                    "industry_name": ["互联网科技", "新能源", "高端制造", "跨境贸易"],
                    "credit_rating": ["AAA", "AA+", "AA"],
                    "cust_scale": ["大型企业", "中型企业", "专精特新"],
                },
                has_org_rls=True,
            ),
            "fact_corp_deposit_acct": TableMetadata(
                table_name="fact_corp_deposit_acct",
                business_name="对公存款账户月度事实表",
                description="1个对公客户对应N个存款账户的月度余额、付息率与利息支出事实表。",
                columns={
                    "acct_id": "存款账户号",
                    "cust_id": "对公客户ID",
                    "org_id": "开户支行编码",
                    "month_id": "月份分区键 (2026-10/2026-11)",
                    "acct_type": "账户类型 (一般活期/结构性存款)",
                    "bal_wan": "账户日均余额(万元)",
                    "interest_rate_pct": "年化付息率(%)",
                    "interest_cost_wan": "月度利息支出(万元)",
                },
                sample_values={"acct_type": ["一般活期", "结构性存款"], "month_id": ["2026-10", "2026-11"]},
                partition_columns=["month_id"],
                has_org_rls=True,
            ),
            "fact_corp_loan_contract": TableMetadata(
                table_name="fact_corp_loan_contract",
                business_name="对公贷款合同月度事实表",
                description="1个对公客户对应M笔贷款合同的本金、贷款执行利率、月度利息收入及不良本金事实表。",
                columns={
                    "contract_id": "贷款合同编号",
                    "cust_id": "对公客户ID",
                    "org_id": "放款支行编码",
                    "month_id": "月份分区键 (2026-10/2026-11)",
                    "loan_product": "信贷产品 (制造业中长期贷/供应链融资/科创信用贷)",
                    "principal_wan": "贷款本金余额(万元)",
                    "loan_rate_pct": "年化贷款执行利率(%)",
                    "interest_income_wan": "月度利息收入(万元)",
                    "npl_principal_wan": "其中不良贷款本金(万元)",
                },
                sample_values={
                    "loan_product": ["制造业中长期贷", "供应链融资", "科创信用贷"],
                    "month_id": ["2026-10", "2026-11"],
                },
                partition_columns=["month_id"],
                has_org_rls=True,
            ),
            "ads_cust_hnw_profile": TableMetadata(
                table_name="ads_cust_hnw_profile",
                business_name="高净值客群探索分析宽表",
                description="高净值客户层级、AUM、近90天单笔最大转账金额、私募基金持有情况、客户经理任职月数等探索指标。",
                columns={
                    "cust_id": "客户唯一编号",
                    "cust_name": "[PII受控脱敏] 客户姓名",
                    "id_card": "[PII受控脱敏] 身份证号",
                    "phone": "[PII受控脱敏] 手机号",
                    "org_id": "管户支行编码",
                    "branch_id": "一级分行编码",
                    "branch_name": "一级分行名称",
                    "cust_tier": "客户层级 (PRIVATE_BANK=私行, DIAMOND=钻石, GOLD=黄金)",
                    "aum_wan": "当前AUM(万元)",
                    "max_single_txn_90d_wan": "近90天单笔最大转账金额(万元)",
                    "hold_private_fund": "是否持有私募基金 (1=是, 0=否)",
                    "hold_structured_dep": "是否持有结构性存款 (1=是, 0=否)",
                    "industry_name": "客户所属行业",
                    "rm_tenure_months": "管户客户经理任职月数",
                },
                sample_values={
                    "branch_name": ["深圳分行", "华东分行", "北京分行"],
                    "cust_tier": ["PRIVATE_BANK", "DIAMOND", "GOLD"],
                    "industry_name": ["互联网科技", "新能源制造", "高端制造", "半导体"],
                },
                pii_columns=["cust_name", "id_card", "phone"],
                has_org_rls=True,
            ),
            "ads_wealth_aum_monthly": TableMetadata(
                table_name="ads_wealth_aum_monthly",
                business_name="零售财富AUM月度多维拆解表",
                description="按月份、分行、产品大类、客群层级统计的零售AUM，专用于归因分析与异动拆解。",
                columns={
                    "month_id": "统计月份分区键 (YYYY-MM)",
                    "org_id": "支行编码",
                    "branch_id": "一级分行编码",
                    "branch_name": "一级分行名称",
                    "product_category": "产品大类 (定期存款/私募理财/公募基金/银行理财)",
                    "cust_tier": "客群层级 (PRIVATE_BANK/DIAMOND/GOLD)",
                    "aum_wan": "月末AUM(万元)",
                },
                sample_values={
                    "product_category": ["定期存款", "私募理财", "公募基金", "银行理财"],
                    "month_id": ["2026-10", "2026-11"],
                },
                partition_columns=["month_id"],
                has_org_rls=True,
            ),
            "dim_org": TableMetadata(
                table_name="dim_org",
                business_name="银行机构层级维表",
                description="总行-一级分行-支行三级机构字典表。",
                columns={"org_id": "机构号", "org_name": "机构名", "org_level": "层级", "parent_org_id": "父机构", "region_name": "区域"},
                sample_values={"region_name": ["华东", "华南", "华北"]},
                has_org_rls=False,
                allowed_for_l2=True,
            ),
            "dim_calendar": TableMetadata(
                table_name="dim_calendar",
                business_name="金融交易与会计日历维表",
                description="自然日、月份、是否交易日、是否月末标记。",
                columns={"biz_date": "日期", "month_id": "月份", "year_id": "年份", "is_trading_day": "是否交易日", "is_month_end": "是否月末"},
                sample_values={},
                has_org_rls=False,
                allowed_for_l2=True,
            ),
        }

    def _init_golden_sqls(self) -> List[GoldenSQLCase]:
        return [
            GoldenSQLCase(
                question="查一下近3个月在深圳分行单笔转账超500万且持有私募基金的高净值客户数",
                sql=(
                    "SELECT branch_name, COUNT(DISTINCT cust_id) AS hnw_cust_cnt, "
                    "ROUND(SUM(aum_wan), 2) AS total_aum_wan "
                    "FROM ads_cust_hnw_profile "
                    "WHERE branch_id = '440300' "
                    "AND max_single_txn_90d_wan > 500 "
                    "AND hold_private_fund = 1 "
                    "GROUP BY branch_name"
                ),
                tags=["L2", "高净值", "私募基金", "大额转账"],
            ),
            GoldenSQLCase(
                question="查询客户经理任职不满1年的私行客户数及平均AUM",
                sql=(
                    "SELECT branch_name, COUNT(DISTINCT cust_id) AS cust_cnt, "
                    "ROUND(AVG(aum_wan), 2) AS avg_aum_wan "
                    "FROM ads_cust_hnw_profile "
                    "WHERE rm_tenure_months < 12 AND cust_tier = 'PRIVATE_BANK' "
                    "GROUP BY branch_name"
                ),
                tags=["L2", "客户经理", "私行"],
            ),
            GoldenSQLCase(
                question="按行业统计私行客户分布及总AUM",
                sql=(
                    "SELECT industry_name, COUNT(DISTINCT cust_id) AS cust_cnt, "
                    "ROUND(SUM(aum_wan), 2) AS total_aum_wan "
                    "FROM ads_cust_hnw_profile "
                    "WHERE cust_tier = 'PRIVATE_BANK' "
                    "GROUP BY industry_name ORDER BY total_aum_wan DESC"
                ),
                tags=["L2", "行业", "私行"],
            ),
            GoldenSQLCase(
                question="统计上月各信贷产品的贷款合同本金与利息收入",
                sql=(
                    "SELECT loan_product, ROUND(SUM(principal_wan), 2) AS total_principal_wan, "
                    "ROUND(SUM(interest_income_wan), 2) AS total_income_wan "
                    "FROM fact_corp_loan_contract WHERE month_id = '2026-11' "
                    "GROUP BY loan_product ORDER BY total_principal_wan DESC"
                ),
                tags=["L2", "信贷产品", "贷款合同"],
            ),
        ]

    def _rebuild_retrievers(self) -> None:
        self.metric_retriever = HybridRetriever(
            [
                (
                    m.code,
                    f"{m.code} {m.display_name} {' '.join(m.synonyms)} {m.description}",
                    m,
                )
                for m in self.metrics.values()
            ]
        )
        self.org_retriever = HybridRetriever(
            [
                (oid, f"{meta['org_name']} {' '.join(meta['aliases'])}", meta)
                for oid, meta in self.org_tree.items()
            ]
        )
        self.table_retriever = HybridRetriever(
            [
                (
                    t.table_name,
                    f"{t.table_name} {t.business_name} {t.description} "
                    + " ".join(f"{k} {v}" for k, v in t.columns.items()),
                    t,
                )
                for t in self.tables.values()
                if t.allowed_for_l2
            ]
        )
        self.golden_retriever = HybridRetriever(
            [
                (f"golden_{i}", f"{c.question} {' '.join(c.tags)}", c)
                for i, c in enumerate(self.golden_sqls)
            ]
        )

    def add_golden_sql(self, question: str, sql: str, tags: Optional[List[str]] = None) -> None:
        self.golden_sqls.append(GoldenSQLCase(question=question, sql=sql, tags=tags or ["flywheel"]))
        self._rebuild_retrievers()

    def add_org_synonym(self, org_id: str, synonym: str) -> None:
        if org_id in self.org_tree and synonym not in self.org_tree[org_id]["aliases"]:
            self.org_tree[org_id]["aliases"].append(synonym)
            self._rebuild_retrievers()
