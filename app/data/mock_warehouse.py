"""Realistic Multi-Table Financial Data Warehouse (SQLite) for Enterprise ChatBI.

Designed specifically to test real enterprise data engineering pitfalls:
  1. Star/Snowflake Multi-Fact Schema with 1:N Fan-out Trap:
     - dim_corp_customer (1 customer)
         ├──< fact_corp_deposit_acct (N deposit accounts: balance, interest rate, interest cost)
         └──< fact_corp_loan_contract (M loan contracts: principal, loan rate, interest income, NPL)
     Naive JOIN across both fact tables inflates sums by N*M! Requires Multi-CTE pre-aggregation.
  2. Full Time-Intelligence Series on `ads_fin_core_daily`:
     - Prior year snapshot (2025-11-30, 2025-12-07) -> YoY (同比)
     - Year-start snapshot (2026-01-01)             -> YTD (年初至今增量)
     - Prior month-end (2026-10-31, 2026-11-30)     -> MoM (环比)
     - Continuous 37-day daily series (2026-11-01..2026-12-07) -> Rolling 7D/30D Avg &
       Time-Series Z-Score/IQR Anomaly Detection (with injected spike on 2026-11-25).
  3. Multi-dimensional Wealth AUM (`ads_wealth_aum_monthly`) for Adtributor JS-divergence attribution.
  4. High-Net-Worth Customer Mart (`ads_cust_hnw_profile`) with PII columns for RLS & Dynamic Masking.
"""

from __future__ import annotations

import math
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple


SCHEMA_SQL = """
DROP TABLE IF EXISTS dim_org;
DROP TABLE IF EXISTS dim_calendar;
DROP TABLE IF EXISTS dim_corp_customer;
DROP TABLE IF EXISTS fact_corp_deposit_acct;
DROP TABLE IF EXISTS fact_corp_loan_contract;
DROP TABLE IF EXISTS ads_fin_core_daily;
DROP TABLE IF EXISTS ads_cust_hnw_profile;
DROP TABLE IF EXISTS ads_wealth_aum_monthly;

CREATE TABLE dim_org (
    org_id TEXT PRIMARY KEY,
    org_name TEXT NOT NULL,
    org_level INTEGER NOT NULL,          -- 1: HQ, 2: Branch, 3: Sub-branch
    parent_org_id TEXT,
    region_name TEXT NOT NULL
);

CREATE TABLE dim_calendar (
    biz_date TEXT PRIMARY KEY,           -- YYYY-MM-DD
    month_id TEXT NOT NULL,              -- YYYY-MM
    year_id TEXT NOT NULL,               -- YYYY
    is_trading_day INTEGER NOT NULL,     -- 1/0
    is_month_end INTEGER NOT NULL        -- 1/0
);

CREATE TABLE dim_corp_customer (
    cust_id TEXT PRIMARY KEY,
    cust_code TEXT NOT NULL,
    org_id TEXT NOT NULL,
    branch_id TEXT NOT NULL,
    branch_name TEXT NOT NULL,
    industry_name TEXT NOT NULL,         -- 高端制造 / 互联网科技 / 新能源 / 跨境贸易
    credit_rating TEXT NOT NULL,         -- AAA / AA+ / AA / A
    cust_scale TEXT NOT NULL             -- 大型企业 / 中型企业 / 专精特新
);

CREATE TABLE fact_corp_deposit_acct (
    acct_id TEXT PRIMARY KEY,
    cust_id TEXT NOT NULL,
    org_id TEXT NOT NULL,
    month_id TEXT NOT NULL,              -- 2026-10 / 2026-11
    acct_type TEXT NOT NULL,             -- 一般活期 / 协定存款 / 结构性存款
    bal_wan REAL NOT NULL,               -- 账户日均余额 (万元)
    interest_rate_pct REAL NOT NULL,     -- 年化付息率 (%)
    interest_cost_wan REAL NOT NULL      -- 月度利息支出 (万元) = bal_wan * rate / 100 / 12
);

CREATE TABLE fact_corp_loan_contract (
    contract_id TEXT PRIMARY KEY,
    cust_id TEXT NOT NULL,
    org_id TEXT NOT NULL,
    month_id TEXT NOT NULL,              -- 2026-10 / 2026-11
    loan_product TEXT NOT NULL,          -- 制造业中长期贷 / 供应链融资 / 科创信用贷
    principal_wan REAL NOT NULL,         -- 贷款本金余额 (万元)
    loan_rate_pct REAL NOT NULL,         -- 年化贷款利率 (%)
    interest_income_wan REAL NOT NULL,   -- 月度利息收入 (万元) = principal_wan * rate / 100 / 12
    npl_principal_wan REAL NOT NULL      -- 其中不良本金 (万元)
);

CREATE TABLE ads_fin_core_daily (
    biz_date TEXT NOT NULL,
    month_id TEXT NOT NULL,
    org_id TEXT NOT NULL,
    branch_id TEXT NOT NULL,
    org_name TEXT NOT NULL,
    branch_name TEXT NOT NULL,
    business_line TEXT NOT NULL,         -- CORP / RETAIL
    currency TEXT NOT NULL,              -- CNY / USD_EQ_CNY
    deposit_scope TEXT NOT NULL,         -- GENERAL / INTERBANK
    deposit_bal_eod REAL NOT NULL,       -- 期末时点存款余额 (万元)
    deposit_bal_mavg REAL NOT NULL,      -- 月日均存款余额 (万元)
    loan_bal_eod REAL NOT NULL,          -- 期末贷款余额 (万元)
    npl_bal_eod REAL NOT NULL,           -- 不良贷款余额 (万元)
    provision_bal_eod REAL NOT NULL,     -- 贷款损失准备余额 (万元)
    retail_aum_eod REAL NOT NULL         -- 零售AUM期末余额 (万元)
);

CREATE INDEX idx_core_daily_date_org ON ads_fin_core_daily(biz_date, org_id);
CREATE INDEX idx_corp_dep_cust_month ON fact_corp_deposit_acct(cust_id, month_id, org_id);
CREATE INDEX idx_corp_loan_cust_month ON fact_corp_loan_contract(cust_id, month_id, org_id);

CREATE TABLE ads_cust_hnw_profile (
    cust_id TEXT PRIMARY KEY,
    cust_name TEXT NOT NULL,             -- PII: 客户姓名
    id_card TEXT NOT NULL,               -- PII: 身份证号
    phone TEXT NOT NULL,                 -- PII: 手机号
    org_id TEXT NOT NULL,
    branch_id TEXT NOT NULL,
    branch_name TEXT NOT NULL,
    cust_tier TEXT NOT NULL,             -- PRIVATE_BANK / DIAMOND / GOLD
    aum_wan REAL NOT NULL,               -- 当前AUM (万元)
    max_single_txn_90d_wan REAL NOT NULL,-- 近90天单笔最大转账 (万元)
    hold_private_fund INTEGER NOT NULL,  -- 是否持有私募基金 (1/0)
    hold_structured_dep INTEGER NOT NULL,-- 是否持有结构性存款 (1/0)
    industry_name TEXT NOT NULL,
    rm_tenure_months INTEGER NOT NULL    -- 客户经理任职月数
);

CREATE TABLE ads_wealth_aum_monthly (
    month_id TEXT NOT NULL,              -- YYYY-MM
    org_id TEXT NOT NULL,
    branch_id TEXT NOT NULL,
    branch_name TEXT NOT NULL,
    product_category TEXT NOT NULL,      -- 定期存款 / 公募基金 / 私募理财 / 银行理财
    cust_tier TEXT NOT NULL,             -- PRIVATE_BANK / DIAMOND / GOLD
    aum_wan REAL NOT NULL                -- 月末AUM (万元)
);
"""


def _generate_daily_dates() -> List[Tuple[str, str, str, int, int]]:
    """Generate key historical anchor dates + continuous 37-day window (2026-11-01..2026-12-07)."""
    anchors = [
        date(2025, 11, 30),  # Prior-year Nov end (YoY for 2026-11)
        date(2025, 12, 7),   # Prior-year T-1 anchor (YoY for 2026-12-07)
        date(2026, 1, 1),    # Year start anchor (YTD baseline)
        date(2026, 10, 31),  # Prior month-end (MoM baseline for 2026-11)
    ]
    start = date(2026, 11, 1)
    end = date(2026, 12, 7)
    cur = start
    while cur <= end:
        anchors.append(cur)
        cur += timedelta(days=1)

    unique_dates = sorted(set(anchors))
    rows = []
    for d in unique_dates:
        is_weekday = 1 if d.weekday() < 5 else 0
        next_day = d + timedelta(days=1)
        is_month_end = 1 if next_day.month != d.month else 0
        rows.append((d.isoformat(), d.strftime("%Y-%m"), d.strftime("%Y"), is_weekday, is_month_end))
    return rows


def init_mock_warehouse(db_path: Path) -> None:
    """Create and seed the multi-table enterprise financial SQLite warehouse."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(SCHEMA_SQL)

        orgs = [
            ("000000", "总行", 1, None, "全国"),
            ("310000", "华东分行", 2, "000000", "华东"),
            ("310101", "上海陆家嘴支行", 3, "310000", "华东"),
            ("310102", "杭州西湖支行", 3, "310000", "华东"),
            ("310103", "南京新街口支行", 3, "310000", "华东"),
            ("440300", "深圳分行", 2, "000000", "华南"),
            ("440301", "深圳福田支行", 3, "440300", "华南"),
            ("440302", "深圳南山科技园支行", 3, "440300", "华南"),
            ("440303", "深圳罗湖支行", 3, "440300", "华南"),
            ("440304", "深圳前海支行", 3, "440300", "华南"),
            ("440305", "深圳宝安支行", 3, "440300", "华南"),
            ("440306", "深圳龙岗支行", 3, "440300", "华南"),
            ("110000", "北京分行", 2, "000000", "华北"),
            ("110101", "北京金融街支行", 3, "110000", "华北"),
            ("110102", "北京中关村支行", 3, "110000", "华北"),
        ]
        conn.executemany("INSERT INTO dim_org VALUES (?, ?, ?, ?, ?)", orgs)

        calendar_rows = _generate_daily_dates()
        conn.executemany("INSERT INTO dim_calendar VALUES (?, ?, ?, ?, ?)", calendar_rows)

        # --- Seed Star-Schema Corporate Customer + Multi-Account Deposit & Multi-Contract Loan ---
        # Deliberately 2~3 deposit accounts AND 2~3 loan contracts per customer so naive JOIN inflates sums!
        corp_customers = [
            ("CORP01", "SZ-TECH-01", "440302", "440300", "深圳分行", "互联网科技", "AAA", "大型企业"),
            ("CORP02", "SZ-NEV-02", "440301", "440300", "深圳分行", "新能源", "AA+", "大型企业"),
            ("CORP03", "SZ-TRD-03", "440304", "440300", "深圳分行", "跨境贸易", "AA", "中型企业"),
            ("CORP04", "HD-MFG-01", "310101", "310000", "华东分行", "高端制造", "AAA", "大型企业"),
            ("CORP05", "HD-NEV-02", "310102", "310000", "华东分行", "新能源", "AA+", "专精特新"),
            ("CORP06", "BJ-MFG-01", "110101", "110000", "北京分行", "高端制造", "AAA", "大型企业"),
            ("CORP07", "BJ-TECH-02", "110102", "110000", "北京分行", "互联网科技", "AA+", "专精特新"),
        ]
        conn.executemany("INSERT INTO dim_corp_customer VALUES (?, ?, ?, ?, ?, ?, ?, ?)", corp_customers)

        dep_accts: List[Tuple[Any, ...]] = []
        loan_contracts: List[Tuple[Any, ...]] = []

        # Seed 2026-10 and 2026-11 to also support LMDI Volume-vs-Rate Interest Income/Cost decomposition!
        # In 2026-11: Loan volume grows (+12%), while loan interest rate drops (-35 bps due to LPR cut),
        # creating a classic ALM Volume-vs-Rate trade-off for LMDI decomposition!
        for idx, (cid, _, oid, _, _, _, rating, _) in enumerate(corp_customers, 1):
            base_dep = 18_000.0 + idx * 4_500.0
            base_loan = 15_000.0 + idx * 5_000.0
            base_loan_rate = 3.85 if rating == "AAA" else (4.15 if rating == "AA+" else 4.55)

            for m_idx, (month_id, vol_mult, rate_delta) in enumerate(
                [("2026-10", 1.00, 0.00), ("2026-11", 1.12, -0.35)]
            ):
                # 2 deposit accounts per customer (N = 2)
                for a_no, (atype, share, dep_rate) in enumerate(
                    [("一般活期", 0.45, 0.35), ("结构性存款", 0.55, 2.25 + (0.10 if m_idx == 1 else 0.0))], 1
                ):
                    bal = round(base_dep * share * (1.05 if m_idx == 1 else 1.0), 2)
                    cost = round(bal * dep_rate / 100.0 / 12.0, 4)
                    dep_accts.append(
                        (f"DA-{cid}-{month_id}-{a_no}", cid, oid, month_id, atype, bal, round(dep_rate, 4), cost)
                    )

                # 3 loan contracts per customer (M = 3 -> Naive JOIN inflates deposits by 3x & loans by 2x!)
                for c_no, (lprod, lshare, spread) in enumerate(
                    [("制造业中长期贷", 0.50, 0.0), ("供应链融资", 0.30, 0.25), ("科创信用贷", 0.20, 0.40)], 1
                ):
                    prin = round(base_loan * lshare * vol_mult, 2)
                    lrate = round(base_loan_rate + spread + rate_delta, 4)
                    inc = round(prin * lrate / 100.0 / 12.0, 4)
                    npl_p = round(prin * 0.015, 2) if (rating == "AA" and c_no == 3) else 0.0
                    loan_contracts.append(
                        (f"LC-{cid}-{month_id}-{c_no}", cid, oid, month_id, lprod, prin, lrate, inc, npl_p)
                    )

        conn.executemany("INSERT INTO fact_corp_deposit_acct VALUES (?, ?, ?, ?, ?, ?, ?, ?)", dep_accts)
        conn.executemany("INSERT INTO fact_corp_loan_contract VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", loan_contracts)

        # --- Seed Core Daily Snapshot Table across all calendar dates ---
        subbranches = [
            ("310101", "310000", "上海陆家嘴支行", "华东分行", 2.4, 0.0110),
            ("310102", "310000", "杭州西湖支行", "华东分行", 1.7, 0.0145),
            ("310103", "310000", "南京新街口支行", "华东分行", 1.2, 0.0180),
            ("440301", "440300", "深圳福田支行", "深圳分行", 2.2, 0.0120),
            ("440302", "440300", "深圳南山科技园支行", "深圳分行", 2.6, 0.0105),
            ("440303", "440300", "深圳罗湖支行", "深圳分行", 1.5, 0.0160),
            ("440304", "440300", "深圳前海支行", "深圳分行", 1.9, 0.0130),
            ("440305", "440300", "深圳宝安支行", "深圳分行", 1.3, 0.0175),
            ("440306", "440300", "深圳龙岗支行", "深圳分行", 0.9, 0.0250),
            ("110101", "110000", "北京金融街支行", "北京分行", 2.5, 0.0095),
            ("110102", "110000", "北京中关村支行", "北京分行", 1.8, 0.0135),
        ]

        core_rows: List[Tuple[Any, ...]] = []
        for biz_date, month_id, _, _, _ in calendar_rows:
            # Deterministic multipliers for YoY, YTD, MoM, and smooth daily curve + 1 anomaly spike
            if biz_date == "2025-11-30":
                dep_mult, aum_mult = 0.91, 0.88
            elif biz_date == "2025-12-07":
                dep_mult, aum_mult = 0.92, 0.89
            elif biz_date == "2026-01-01":
                dep_mult, aum_mult = 0.95, 0.92
            elif biz_date == "2026-10-31":
                dep_mult, aum_mult = 1.00, 1.00
            elif biz_date == "2026-11-30":
                dep_mult, aum_mult = 1.04, 0.94
            elif biz_date == "2026-12-07":
                dep_mult, aum_mult = 1.06, 0.96
            else:
                # Smooth daily progression during Nov/Dec 2026
                day_offset = (date.fromisoformat(biz_date) - date(2026, 11, 1)).days
                wave = 0.004 * math.sin(day_offset * 0.5)
                dep_mult = round(1.00 + (0.06 * day_offset / 36.0) + wave, 5)
                aum_mult = round(1.00 - (0.04 * day_offset / 36.0) + wave * 0.5, 5)
                # Inject realistic corporate quarter/settlement spike anomaly on 2026-11-25 (> 4 sigma!)
                if biz_date == "2026-11-25":
                    dep_mult = round(dep_mult * 1.24, 5)

            for idx_sb, (org_id, branch_id, org_name, branch_name, scale, npl_rate) in enumerate(subbranches):
                # Differentiate loan intensity slightly across sub-branches so Loan-to-Deposit ratios vary realistically (71%~87%)
                ldr_factor = 0.90 + 0.022 * idx_sb
                corp_dep_eod = round(50_000 * scale * dep_mult, 2)
                corp_dep_mavg = round(47_500 * scale * dep_mult, 2)
                corp_loan = round(42_000 * scale * ldr_factor * dep_mult, 2)
                corp_npl = round(corp_loan * npl_rate, 2)
                corp_prov = round(corp_npl * 2.35, 2)
                core_rows.append(
                    (
                        biz_date, month_id, org_id, branch_id, org_name, branch_name,
                        "CORP", "CNY", "GENERAL",
                        corp_dep_eod, corp_dep_mavg, corp_loan, corp_npl, corp_prov, 0.0,
                    )
                )

                ib_dep_eod = round(8_000 * scale * dep_mult, 2)
                ib_dep_mavg = round(7_600 * scale * dep_mult, 2)
                core_rows.append(
                    (
                        biz_date, month_id, org_id, branch_id, org_name, branch_name,
                        "CORP", "CNY", "INTERBANK",
                        ib_dep_eod, ib_dep_mavg, 0.0, 0.0, 0.0, 0.0,
                    )
                )

                ret_dep_eod = round(32_000 * scale * dep_mult, 2)
                ret_dep_mavg = round(30_800 * scale * dep_mult, 2)
                ret_loan = round(24_000 * scale * dep_mult, 2)
                ret_npl = round(ret_loan * (npl_rate * 0.85), 2)
                ret_prov = round(ret_npl * 2.60, 2)
                ret_aum = round(65_000 * scale * aum_mult, 2)
                core_rows.append(
                    (
                        biz_date, month_id, org_id, branch_id, org_name, branch_name,
                        "RETAIL", "CNY", "GENERAL",
                        ret_dep_eod, ret_dep_mavg, ret_loan, ret_npl, ret_prov, ret_aum,
                    )
                )

        conn.executemany(
            "INSERT INTO ads_fin_core_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            core_rows,
        )

        hnw_rows = [
            ("C10001", "张明远", "440301197805121234", "13800138001", "440301", "440300", "深圳分行", "PRIVATE_BANK", 3200.0, 680.0, 1, 1, "互联网科技", 36),
            ("C10002", "李思涵", "440302198209214567", "13800138002", "440302", "440300", "深圳分行", "PRIVATE_BANK", 5400.0, 1200.0, 1, 0, "新能源制造", 48),
            ("C10003", "王建国", "440304197503187890", "13800138003", "440304", "440300", "深圳分行", "DIAMOND", 1100.0, 520.0, 1, 1, "跨境贸易", 10),
            ("C10004", "陈雅婷", "440302198811052345", "13800138004", "440302", "440300", "深圳分行", "PRIVATE_BANK", 2800.0, 410.0, 1, 1, "生物医药", 24),
            ("C10005", "赵志强", "440301197207096789", "13800138005", "440301", "440300", "深圳分行", "PRIVATE_BANK", 4100.0, 890.0, 0, 1, "房地产", 18),
            ("C10006", "周晓峰", "440303198004223456", "13800138006", "440303", "440300", "深圳分行", "PRIVATE_BANK", 2600.0, 610.0, 1, 0, "半导体", 8),
            ("C20001", "林婉清", "310101197906154321", "13900139001", "310101", "310000", "华东分行", "PRIVATE_BANK", 6200.0, 1500.0, 1, 1, "高端制造", 42),
            ("C20002", "吴海涛", "310102198312087654", "13900139002", "310102", "310000", "华东分行", "PRIVATE_BANK", 3500.0, 720.0, 1, 0, "电商零售", 14),
            ("C20003", "孙嘉豪", "310103198601198765", "13900139003", "310103", "310000", "华东分行", "DIAMOND", 1300.0, 320.0, 0, 1, "化工材料", 9),
            ("C30001", "郑国华", "110101197408301122", "110101", "110000", "北京分行", "PRIVATE_BANK", 7800.0, 2100.0, 1, 1, "央企能源", 60),
            ("C30002", "钱思琪", "110102198505043344", "13700137002", "110102", "110000", "北京分行", "DIAMOND", 1800.0, 560.0, 1, 0, "人工智能", 6),
        ]
        # Fix C30001 phone tuple length alignment cleanly
        hnw_rows[9] = ("C30001", "郑国华", "110101197408301122", "13700137001", "110101", "110000", "北京分行", "PRIVATE_BANK", 7800.0, 2100.0, 1, 1, "央企能源", 60)

        conn.executemany(
            "INSERT INTO ads_cust_hnw_profile VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            hnw_rows,
        )

        aum_rows = [
            # 2026-10
            ("2026-10", "310101", "310000", "华东分行", "定期存款", "PRIVATE_BANK", 120_000.0),
            ("2026-10", "310101", "310000", "华东分行", "私募理财", "PRIVATE_BANK", 155_000.0),
            ("2026-10", "310102", "310000", "华东分行", "公募基金", "DIAMOND", 98_000.0),
            ("2026-10", "310103", "310000", "华东分行", "银行理财", "GOLD", 65_000.0),
            ("2026-10", "440301", "440300", "深圳分行", "定期存款", "PRIVATE_BANK", 110_000.0),
            ("2026-10", "440302", "440300", "深圳分行", "私募理财", "PRIVATE_BANK", 142_000.0),
            ("2026-10", "440303", "440300", "深圳分行", "公募基金", "DIAMOND", 88_000.0),
            ("2026-10", "440304", "440300", "深圳分行", "银行理财", "GOLD", 60_000.0),
            ("2026-10", "110101", "110000", "北京分行", "定期存款", "PRIVATE_BANK", 130_000.0),
            ("2026-10", "110101", "110000", "北京分行", "私募理财", "PRIVATE_BANK", 95_000.0),
            ("2026-10", "110102", "110000", "北京分行", "公募基金", "DIAMOND", 72_000.0),
            ("2026-10", "110102", "110000", "北京分行", "银行理财", "GOLD", 55_000.0),
            # 2026-11
            ("2026-11", "310101", "310000", "华东分行", "定期存款", "PRIVATE_BANK", 125_000.0),
            ("2026-11", "310101", "310000", "华东分行", "私募理财", "PRIVATE_BANK", 125_000.0),
            ("2026-11", "310102", "310000", "华东分行", "公募基金", "DIAMOND", 81_000.0),
            ("2026-11", "310103", "310000", "华东分行", "银行理财", "GOLD", 65_000.0),
            ("2026-11", "440301", "440300", "深圳分行", "定期存款", "PRIVATE_BANK", 114_000.0),
            ("2026-11", "440302", "440300", "深圳分行", "私募理财", "PRIVATE_BANK", 124_000.0),
            ("2026-11", "440303", "440300", "深圳分行", "公募基金", "DIAMOND", 74_000.0),
            ("2026-11", "440304", "440300", "深圳分行", "银行理财", "GOLD", 60_000.0),
            ("2026-11", "110101", "110000", "北京分行", "定期存款", "PRIVATE_BANK", 132_000.0),
            ("2026-11", "110101", "110000", "北京分行", "私募理财", "PRIVATE_BANK", 95_000.0),
            ("2026-11", "110102", "110000", "北京分行", "公募基金", "DIAMOND", 72_000.0),
            ("2026-11", "110102", "110000", "北京分行", "银行理财", "GOLD", 55_000.0),
        ]
        conn.executemany(
            "INSERT INTO ads_wealth_aum_monthly VALUES (?, ?, ?, ?, ?, ?, ?)",
            aum_rows,
        )

        conn.commit()
    finally:
        conn.close()


class WarehouseExecutor:
    """Read-only SQLite query executor with EXPLAIN QUERY PLAN cost inspection."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        if not self.db_path.exists():
            init_mock_warehouse(self.db_path)

    def _connect_readonly(self) -> sqlite3.Connection:
        uri = f"file:{self.db_path}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def explain_query_plan(self, sql: str) -> List[str]:
        conn = self._connect_readonly()
        try:
            rows = conn.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall()
            return [str(dict(r)) for r in rows]
        finally:
            conn.close()

    def execute_select(self, sql: str) -> List[Dict[str, Any]]:
        conn = self._connect_readonly()
        try:
            cur = conn.execute(sql)
            return [dict(row) for row in cur.fetchall()]
        finally:
            conn.close()
